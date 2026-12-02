"""ViSpeak proactive tasks with the paper's shared task instructions."""

import asyncio
import json
import math
from pathlib import Path

from .dialogue_common import (asset, execute, parse_judge, read_json, response_body,
                              save_json, stream_image, summary)

TASKS = {'Anomaly_Warning': 'aw', 'Gesture_Understanding': 'gu', 'Humor_Reaction': 'hr',
         'Visual_Interruption': 'vi', 'Visual_Termination': 'vt', 'Visual_Wake-Up': 'vw'}
REQUESTS = {
    'Visual_Termination': 'Watch for a goodbye gesture. When the person makes that gesture, say goodbye to them. Until then, remain silent. Respond once; do not describe the gesture or answer yes or no.',
    'Visual_Wake-Up': 'Watch for a greeting gesture. When the person makes that gesture, greet them. Until then, remain silent. Respond once; do not describe the gesture or answer yes or no.',
    'Visual_Interruption': 'Watch for body language or a gesture asking you to stop speaking. When it occurs, acknowledge it and stop speaking. Until then, remain silent. Respond once; do not answer yes or no.',
    'Gesture_Understanding': 'Watch for a gesture from the person. When it occurs, explain what the gesture means in the context of the preceding conversation. Until then, remain silent. Respond once; do not answer yes or no.',
    'Anomaly_Warning': 'Watch for an unusual or dangerous event. When it occurs, describe the event and give an appropriate suggestion. Until then, remain silent. Respond once; do not answer yes or no.',
    'Humor_Reaction': 'Watch for a funny event. When it occurs, briefly describe what happened and why it is funny. Until then, remain silent. Respond once; do not answer yes or no.',
}
TASK_INSTRUCTION = ('Watch for the event or condition described in the request. '
    'Remain silent until the video clearly establishes the requested event or condition, '
    'then respond once. Do not give an early response saying that it has not happened. '
    'After responding, remain silent for the rest of this request.')


def load_cases(data_root, annotation_root=None):
    root = Path(data_root)
    annotations = Path(annotation_root) if annotation_root else root / 'annotations'
    cases = []
    for task in TASKS:
        for index, row in enumerate(json.loads((annotations / f'{task}.json').read_text())):
            candidates = [root / row['video'], root / 'videos' / row['video']]
            video = next((p for p in candidates if p.is_file()), candidates[0])
            cases.append(dict(id=f'vispeak:{task}:{index}', task=task,
                              video=str(video), annotation=row))
    return cases


def observation_times(annotation):
    last = annotation['conversations'][-1]
    reference = last.get('timespan', [0, last['time']])
    end, start = reference[-1] + 2, float(annotation.get('video_start_time', 0))
    return [start + i for i in range(1, math.floor(end - start) + 1)]


def in_time(now, reference):
    lo, hi = reference if isinstance(reference, (list, tuple)) else (reference, reference)
    return max(0, lo) <= now <= hi + 2


def judge_prompt(task, response, annotation):
    """Official ViSpeak content rubric, with the original task-specific fields."""
    rubrics = asset('vispeak_rubrics.json')
    target = annotation['conversations'][-1]['value']
    code = TASKS[task]
    if code in {'vt', 'vi', 'vw'}:
        name = dict(vt='TERMINATE', vi='INTERRUPT', vw='WAKE_UP')[code]
        return rubrics[name] + f'GPT text:{response}'
    if code == 'aw':
        return rubrics['ANOMALY'] + f'GPT text:{response}\n\nGround Truth:{target}'
    if code == 'hr':
        return rubrics['HUMOR'] + f'GPT text: {response}\n\nGround Truth:{target}'
    history = ''.join(f"From {item['from']}: {item['value']}\n" for item in annotation['conversations'][:2])
    return rubrics['GESTURE'] + (f"[Dialogue History]:\n{history}\n[Gesture]:{annotation['gesture']}\n\n"
        f'[Reference Text]:{target}\n\n Here is the GPT response to evaluate: {response}\n\n')


async def score_case(case, rounds, judge):
    task, annotation = case['task'], case['annotation']
    first = next((r for r in rounds if r['response']), None)
    reference = annotation['conversations'][-1]
    reference = reference.get('timespan', reference['time'])
    if first is None or not in_time(first['time'], reference):
        return dict(task=TASKS[task], value=0, time_correct=False,
                    response_time=first['time'] if first else None)
    prompt = judge_prompt(task, first['response'], annotation)
    raw = await judge.complete([dict(role='user', content=prompt)])
    judged = parse_judge(raw)
    keys = {'aw': ('description', 'advice'), 'gu': ('gesture', 'context')}.get(TASKS[task], ('score',))
    value = sum(float(judged[key]) for key in keys)
    if not math.isfinite(value) or not 0 <= value <= 5:
        raise ValueError('ViSpeak content score must lie in [0, 5].')
    return dict(task=TASKS[task], value=value, time_correct=True,
                response_time=first['time'], judge_raw=raw)


async def evaluate_case(case, model, judge, destination):
    from streamapd.agent import FramePool, QuestionState, StreamAgent, TaskSpec
    from streamapd.media import Video
    from streamapd.conversation import build_messages, SYSTEM_PROMPT

    saved = destination / 'inference.json'
    if saved.exists():
        record = read_json(saved)
        record['scores'] = [await score_case(case, record['rounds'], judge)]
        return record
    video = Video(case['video'])
    annotation = case['annotation']
    start = float(annotation.get('video_start_time', 0))
    observations = observation_times(annotation)
    if isinstance(model, StreamAgent):
        prior = () if any(k in case['task'] for k in ('Anomaly', 'Humor', 'Wake-Up')) else tuple(
            dict(role='user' if t['from'] == 'human' else 'assistant', content=t['value'])
            for t in annotation['conversations'][:-1]
        )
        direct = case['task'] in {'Visual_Wake-Up', 'Visual_Termination', 'Visual_Interruption'}
        agent = model.with_task(TaskSpec(
            instruction=TASK_INSTRUCTION, mode='alert_once' if direct else None,
            prior_messages=prior, direct_reply=direct))
        state = QuestionState(REQUESTS[case['task']], start, max_frames=64, question_id=case['id'])
        pool = FramePool(64, fps=1.0)
        rounds = []
        for now in observations:
            frames = await asyncio.to_thread(video.sample, max(start, now - 64), now, 1, 64, 4)
            frames = [dict(f, image=stream_image(f['image'])) for f in frames if start - 1e-7 <= f['time'] <= now + 1e-7]
            if not frames:
                raise ValueError('No frame inside the annotated visible interval.')
            out = await agent.step(frames, state, observation_time=now, frame_pool=pool)
            response = out['answer'] if out['decision'] == 'Response' else ''
            rounds.append(dict(time=now, response=response, output=out))
            if response:
                break
        record = dict(id=case['id'], task=case['task'], status='ok', rounds=rounds)
        save_json(saved, record)
        record['scores'] = [await score_case(case, rounds, judge)]
        return record

    questions = [dict(time=start, text=REQUESTS[case['task']])]
    prefix = []
    for turn in annotation['conversations'][:-1]:
        if turn['from'] == 'human':
            prefix.append(dict(role='user', content=turn['value']))
        elif turn['from'] == 'gpt':
            prefix.append(dict(role='assistant', content='</Response>' + turn['value']))
    history, rounds = [], []
    system = SYSTEM_PROMPT.rstrip() + '\n\nTask requirements:\n' + TASK_INSTRUCTION
    for now in observations:
        frames = await asyncio.to_thread(video.sample, max(start, now - 64), now, 1, 64, 4)
        frames = [dict(f, image=stream_image(f['image'])) for f in frames if start - 1e-7 <= f['time'] <= now + 1e-7]
        if not frames:
            raise ValueError('No frame inside the annotated visible interval.')
        delivery = [f['time'] for f in frames]
        delivery[-1] = now
        messages = build_messages(frames, delivery, questions, history, system_prompt=system)
        messages[1:1] = prefix
        generated = await model.generate(messages)
        response = response_body(generated)
        history.append(dict(time=now, raw_content=generated['raw_content']))
        rounds.append(dict(time=now, response=response, output=generated))
        if response:
            break
    record = dict(id=case['id'], task=case['task'], status='ok', rounds=rounds)
    save_json(saved, record)
    record['scores'] = [await score_case(case, rounds, judge)]
    return record


def aggregate(records, expected):
    result = summary(records, expected, scale=1)
    tasks = result['by_task']
    names = list(TASKS.values())
    result['Overall'] = sum(tasks[t]['score'] for t in names) / 6 if all(
        t in tasks and tasks[t]['score'] is not None for t in names) else None
    result['score_range'] = [0, 5]
    return result


async def run(args):
    return await execute(args, 'vispeak', load_cases(args.data_root, getattr(args, 'annotation_root', None)),
                         evaluate_case, aggregate)
