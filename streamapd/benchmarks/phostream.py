"""PhoStream's released sparse schedule and complete-session answer matching.

Matching is adapted from Lucky-Lance/PhoStream (MIT); see licenses/.
"""

import asyncio
from collections import Counter
import json
import math
from pathlib import Path

from .dialogue_common import asset, execute, parse_judge, read_json, response_body, save_json


def seconds(value):
    if isinstance(value, (float, int)):
        return int(value)
    parts = str(value).split(':')
    return int(sum(float(v) * 60 ** i for i, v in enumerate(reversed(parts))))


def normalize_events(sample):
    if 'sqa' in sample:
        return sample['sqa']
    events = []
    for item in sample['verified_responses']:
        kind = item.get('time_type', 'backward').lower()
        kind = 'forward' if kind in {'future', 'proactive', 'forward'} else ('instant' if kind == 'instant' else 'backward')
        question = dict(timestamp=item['timestamp_question'], question=item['user_query'], type=kind)
        if item.get('options') is not None:
            question['options'] = item['options']
        if kind == 'forward':
            events.extend([question, dict(timestamp=item.get('timestamp_proactive', item['timestamp_question']),
                                         response=item['response'])])
        else:
            events.append(dict(question, response=item['response']))
    return events


def load_cases(data_root):
    root = Path(data_root)
    source = root / 'phostream_annotations.json'
    rows = json.loads(source.read_text())
    cases = []
    for index, sample in enumerate(rows):
        relative = sample.get('video') or sample['video_path']
        candidates = [root / 'videos' / relative, root / relative]
        video = next((p for p in candidates if p.is_file()), candidates[0])
        cases.append(dict(id=f'phostream:{index}', task='session', video=str(video),
                          sqa=normalize_events(sample)))
    return cases


def observation_schedule(events, duration):
    """Yield 1 Hz observation timestamps around each annotated event."""
    events = sorted(events, key=lambda e: seconds(e['timestamp']))
    end = min(int(duration), seconds(events[-1]['timestamp']) + 10) if events else 1
    position, active = 0, -1
    for now in range(1, max(1, end) + 1):
        questions = []
        while position < len(events) and seconds(events[position]['timestamp']) <= now:
            event = events[position]
            position += 1
            if event.get('question'):
                questions.append(event)
            if event.get('question') and event.get('response'):
                active = max(active, 1)
            elif event.get('question') or event.get('response'):
                active = max(active, 2)
        active = max(-1, active - 1)
        if active >= 0:
            yield float(now), questions


def logical_questions(events):
    result, index = [], 0
    while index < len(events):
        event = events[index]
        index += 1
        if 'question' not in event:
            continue
        at = seconds(event['timestamp'])
        answer_time, answer = at, event.get('response', '')
        if 'response' not in event and index < len(events):
            following = events[index]
            if 'response' in following and 'question' not in following:
                answer_time, answer = seconds(following['timestamp']), following['response']
                index += 1
        result.append(dict(question_time=at, answer_time=answer_time, question=event['question'],
                           answer=answer, objective='options' in event,
                           task=event.get('type', event.get('task_type', 'DefaultType'))))
    return result


def match_answers(events, responses):
    """Match each non-placeholder response at most once, in question order."""
    config = asset('phostream_scoring.json')
    placeholders = {x.strip().lower() for x in config['placeholders']}
    replies = sorted(responses, key=lambda x: x['time'])
    used, rows = set(), []
    for question in logical_questions(events):
        q = dict(question)
        lo, target = q['question_time'], q['answer_time']
        current, text = target, ''
        for index, response in enumerate(replies):
            now, candidate = response['time'], response['response']
            if index in used or not lo <= now <= target + 2:
                continue
            if candidate == q['answer'] or candidate.strip().lower() not in placeholders:
                if q['task'].lower() in config['forward_tasks'] and now == lo:
                    continue
                current, text = now, candidate
                used.add(index)
                break
        q.update(response_time=current, response=text)
        if current < target:
            q.update(value=0, category='EarlyResponse')
        elif text != q['answer'] and text.strip().lower() in placeholders:
            q.update(value=0, category='NoResponse')
        elif current > (target if lo == target else target + 2):
            q.update(value=0, category='LateResponse')
        elif q['objective']:
            clean = text.strip().replace('.', '')[:1]
            correct = text.lower() == q['answer'].lower() or clean.lower() == q['answer'].lower()
            q.update(value=float(correct), category='Correct' if correct else 'WrongAnswer')
        else:
            q.update(value=None, category='NeedsJudge')
        rows.append(q)
    return rows


async def score_answers(events, responses, judge):
    rows = match_answers(events, responses)
    prompt = asset('phostream_scoring.json')['prompt']
    for row in rows:
        if row['category'] != 'NeedsJudge':
            continue
        messages = [dict(role='user', content=[dict(type='text', text=prompt.format(
            question=row['question'], model_output=row['response'], reference_answer=row['answer']))])]
        raw = await judge.complete(messages)
        judged = parse_judge(raw)
        score = float(judged['score'])
        if not math.isfinite(score) or not 0 <= score <= 5:
            raise ValueError('PhoStream judge score must lie in [0, 5].')
        row.update(value=score / 5, category='PartlyCorrect', judge_raw=raw)
    return rows


async def evaluate_case(case, model, judge, destination):
    from streamapd.agent import FramePool, QuestionState, StreamAgent
    from streamapd.media import Video, cap_long_edge, resize
    from streamapd.conversation import build_messages

    saved = destination / 'inference.json'
    if saved.exists():
        record = read_json(saved)
        record['scores'] = await score_answers(case['sqa'], record['responses'], judge)
        return record
    video = Video(case['video'])
    schedule = list(observation_schedule(case['sqa'], video.duration))
    if isinstance(model, StreamAgent):
        pool = FramePool(64, fps=1.0)
        session_history, responses, observations = [], [], []
        state = active_query = None
        question_count = 0
        for now, events in schedule:
            for event in events:
                question_count += 1
                qid = f'q{question_count}'
                q_time = float(seconds(event['timestamp']))
                text = event['question']
                if event.get('options') is not None:
                    text += f"\nOptions: {event['options']}"
                session_history.append(dict(role='user', time=q_time, text=text, question_id=qid))
                state = QuestionState(event['question'], q_time, max_frames=64,
                                      history=tuple(session_history), question_id=qid)
                active_query = text
            if state is None:
                continue
            frames = await asyncio.to_thread(video.sample, max(0, now - 64), now, 1, 64, 4)
            frames = [dict(f, image=cap_long_edge(f['image'])) for f in frames]
            state.history = tuple(session_history)
            output = await model.step(frames, state, active_query, observation_time=now, frame_pool=pool)
            if output['decision'] == 'Response':
                pool.record_response()
                session_history.append(dict(role='assistant', time=now, text=output['answer'],
                                            question_id=state.question_id))
            projected = output['answer'] if output['decision'] == 'Response' else 'Silent'
            responses.append(dict(time=now, response=projected))
            observations.append(dict(time=now, output=output))
        record = dict(id=case['id'], status='ok', observations=observations, responses=responses)
        save_json(saved, record)
        record['scores'] = await score_answers(case['sqa'], responses, judge)
        return record

    questions, history, responses, observations = [], [], [], []
    for now, events in schedule:
        for event in events:
            text = event['question']
            if event.get('options') is not None:
                text += f"\nOptions: {event['options']}"
            questions.append(dict(time=seconds(event['timestamp']), text=text))
        if not questions:
            continue
        frames = await asyncio.to_thread(video.sample, max(0, now - 64), now, 1, 64, 4)
        frames = [dict(f, image=resize(f['image'])) for f in frames]
        delivery = [f['time'] for f in frames]
        delivery[-1] = now
        messages = build_messages(frames, delivery, questions, history)
        output = await model.generate(messages)
        body = response_body(output)
        projected = body if body else ('Silent' if output.get('valid') and output.get('decision') == 'Silence' else '')
        responses.append(dict(time=now, response=projected))
        history.append(dict(time=now, raw_content=output['raw_content']))
        observations.append(dict(time=now, output=output))
    record = dict(id=case['id'], status='ok', observations=observations, responses=responses)
    save_json(saved, record)
    record['scores'] = await score_answers(case['sqa'], responses, judge)
    return record


def aggregate(records, expected):
    from .dialogue_common import summary
    result = summary(records, expected)
    values = [s['value'] for r in records for s in r.get('scores', [])]
    result['Overall'] = 100 * sum(values) / len(values) if values and all(v is not None for v in values) else None
    result['questions'] = len(values)
    result['categories'] = dict(Counter(s['category'] for r in records for s in r.get('scores', [])))
    return result


async def run(args):
    return await execute(args, 'phostream', load_cases(args.data_root), evaluate_case, aggregate)
