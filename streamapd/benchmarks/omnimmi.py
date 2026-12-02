"""The five visual OmniMMI tasks, including session-level MD/SG scoring."""

import asyncio
import io
import json
from pathlib import Path

from .dialogue_common import asset, execute, parse_judge, read_json, response_body, save_json, summary

TASK_FILES = dict(ap='action_prediction', si='speaker_identification',
                  md='multiturn_dependency_reasoning', sg='dynamic_state_grounding',
                  pa='proactive_alerting')

# Public task semantics from OneStreamer's PA adapter; output syntax is supplied
# by the checkpoint's shared system prompt. Apache-2.0 attribution in licenses/.
PA_INSTRUCTION = '''This is a one-shot proactive alerting task. The first alert is final and cannot be withdrawn, so prioritize precision over an early but uncertain alert.

Keep watching when:
- The available visual evidence is not yet sufficient to satisfy every essential condition in the user's request.
   - A relevant event may be developing, but its identity, attributes, action, or relationship are not yet reliably confirmed.
   - Only part of the request matches, such as the correct person, object, or location without the requested action.
   - A previously suspected candidate is no longer supported or subsequent evidence reveals an inconsistency.

Respond only when:
- All essential entities, attributes, actions, and relationships requested by the user are clearly satisfied by the same observed event.
   - No essential condition remains unconfirmed, and the visual evidence is sufficiently unambiguous that further verification is unnecessary.

   Once these conditions are clearly satisfied, respond promptly. Do not wait for irrelevant continuation or aftermath, but never respond before the requested action or relationship itself is clearly established.

Do not predict what will happen next, infer an unobserved action, or treat a plausible precursor or visually similar event as sufficient evidence.
When uncertain, keep watching. After responding once, do not issue another alert for the same request.'''


def load_cases(data_root):
    root = Path(data_root)
    cases = []
    for task, name in TASK_FILES.items():
        for index, row in enumerate(json.loads((root / f'{name}.json').read_text())):
            cases.append(dict(id=f'omnimmi:{task}:{index}', task=task,
                              video=str(root / 'videos' / row['video']), annotation=row))
    return cases


def request_text(case, turn=0, previous=(), *, agent_mode=False):
    row, task = case['annotation'], case['task']
    if task == 'ap':
        return f"{row['question']}, Please select the next step from the provided vocabulary list: {row['vocab']}."
    if task in {'pa', 'si'}:
        return row['question']
    question = row['qa'][turn]['question']
    if task == 'md' and turn:
        question = question.replace('##ANSWER##', previous[-1])
    if task == 'sg' and agent_mode:
        history = ''.join(
            f"user\n{old['question']}\nassistant\n{ans}\n"
            for old, ans in zip(row['qa'][:turn], previous)
        )
        return history + f'user\n{question}\nassistant\n'
    return question


def question_ends(case, duration):
    if case['task'] in {'md', 'sg'}:
        return [float(q['timestamp'].split('--')[-1]) for q in case['annotation']['qa']]
    return [duration]


def author_indices(frame_count, fps):
    """OmniMMI's one-FPS stride, followed by uniform selection of at most 128."""
    positions = list(range(0, frame_count - 1, max(1, int(fps))))
    if not positions:
        return [0]
    count = min(128, len(positions))
    if count == 1:
        return positions[:1]
    return [positions[int(i * (len(positions) - 1) / (count - 1))] for i in range(count)]


def jpeg_pixels(image, cap=True):
    """Match the released author's JPEG image transport before PNG encoding."""
    from PIL import Image
    buffer = io.BytesIO()
    image.convert('RGB').save(buffer, format='JPEG', quality=95)
    buffer.seek(0)
    image = Image.open(buffer).convert('RGB')
    if cap and max(image.size) > 1280:
        size = tuple(max(1, round(value * 1280 / max(image.size))) for value in image.size)
        image = image.resize(size, Image.Resampling.BICUBIC)
    return image


def sequential_messages(frames, delivery, questions, history):
    """Pair earlier QA rounds in order, including rounds sharing a timestamp."""
    from streamapd.conversation import build_messages
    return build_messages(frames, delivery, questions, history, sequential_questions=True)


def pa_messages(frames, delivery, questions, history, system):
    from streamapd.conversation import build_messages
    retained = [h for h in history if h['raw_content'] != '</Silence>' and
                delivery[0] <= h['time'] < delivery[-1]]
    if retained:
        return build_messages(frames, delivery, questions, retained, system_prompt=system)
    # A quiet PA prefix has one image/user turn, rather than additional
    # timestamp-only turns for the preceding polling calls.
    messages = [dict(role='system', content=system)]
    for index, frame in enumerate(frames):
        content = [dict(type='text', text=f"<{frame['time']:.1f} seconds> "), dict(frame, type='image')]
        if index == 0:
            question = dict(type='text', text=f"\n<0.0 seconds> {questions[0]['text']}\n")
            content.insert(0 if frame['time'] > 0 else len(content), question)
        messages.append(dict(role='user', content=content))
        if index < len(frames) - 1:
            messages.append(dict(role='assistant', content='</Silence>'))
    return messages


def pa_image(image):
    from PIL import Image
    from qwen_vl_utils.vision_process import smart_resize
    height, width = smart_resize(image.height, image.width, factor=32,
                                 min_pixels=3136, max_pixels=100352)
    return image.resize((width, height), Image.Resampling.BICUBIC)


def judge_messages(question, answer, prediction):
    messages = asset('omnimmi_rubric.json')
    # Replace only the three field markers; rubric examples contain literal braces.
    for message in messages:
        for marker, value in [('{question}', question), ('{answer}', answer), ('{prediction}', prediction)]:
            message['content'] = message['content'].replace(marker, value)
    return messages


async def score_case(case, rounds, judge):
    task, annotation = case['task'], case['annotation']
    if task == 'pa':
        first = next((r['time'] for r in rounds if r['response']), None)
        lo, hi = annotation['answer']
        return dict(task=task, value=float(first is not None and lo <= first <= hi), first_response=first)
    correct, judgments = [], []
    for i, row in enumerate(rounds):
        reference = annotation['qa'][i] if task in {'md', 'sg'} else annotation
        if not row['response']:
            correct.append(False)
            judgments.append(None)
            continue
        raw = await judge.complete(judge_messages(reference['question'], reference['answer'], row['response']))
        result = parse_judge(raw)
        if result.get('pred') not in {'yes', 'no'}:
            raise ValueError('OmniMMI judge pred must be yes or no.')
        correct.append(result['pred'] == 'yes')
        judgments.append(raw)
    return dict(task=task, value=float(all(correct)), per_turn_correct=correct,
                mean_turn_accuracy=sum(correct) / len(correct), judge_raw=judgments)


def pa_round_indices(video, total_rounds):
    stride = max(1, round(video.fps))
    indices = [i * stride for i in range(total_rounds)]
    if any(idx / video.fps > i + 1 + 1e-6 for i, idx in enumerate(indices)):
        indices = [min(video.frame_count - 1, int(i * video.fps)) for i in range(total_rounds)]
    return indices


async def evaluate_case(case, model, judge, destination):
    from streamapd.agent import FramePool, QuestionState, StreamAgent, TaskSpec
    from streamapd.agent.prompts import TASK_INSTRUCTIONS
    from streamapd.media import Video, resize
    from streamapd.conversation import SYSTEM_PROMPT

    saved = destination / 'inference.json'
    if saved.exists():
        record = read_json(saved)
        record['scores'] = [await score_case(case, record['rounds'], judge)]
        return record
    video = Video(case['video'])
    task = case['task']
    ends = [float(i + 1) for i in range(int(video.frame_count / video.fps))] if task == 'pa' else question_ends(case, video.duration)
    if isinstance(model, StreamAgent):
        rounds, answers = [], []
        if task == 'pa':
            agent = model.with_task(TaskSpec(instruction=PA_INSTRUCTION, mode='alert_once'))
            state = QuestionState(request_text(case), 0.0, max_frames=32, question_id=case['id'])
            pool = FramePool(32, fps=1.0)
            round_indices = pa_round_indices(video, len(ends))
            for turn, now in enumerate(ends):
                indices = round_indices[max(0, turn - 31) : turn + 1]
                frames = await asyncio.to_thread(video.sample_indices, indices)
                frames = [dict(f, time=f['index'] / video.fps, image=pa_image(f['image'])) for f in frames]
                out = await agent.step(frames, state, observation_time=now, frame_pool=pool)
                response = out['answer'] if out['decision'] == 'Response' else ''
                rounds.append(dict(time=now, response=response, output=out))
                if response:
                    pool.record_response()
                    break
        else:
            instruction = TASK_INSTRUCTIONS['answer_now']
            if task == 'si':
                instruction += (' Track the same person across the video. Use their appearance '
                                'and earlier interactions to link references to that person.')
            agent = model.with_task(TaskSpec(instruction=instruction, mode='answer_now'))
            for turn, now in enumerate(ends):
                source = video
                if task in {'md', 'sg'}:
                    clip = Path(case['video']).parents[1] / 'clips' / f"{Path(case['video']).stem}_{int(now)}.mp4"
                    if not clip.exists():
                        raise FileNotFoundError(f'{clip}: prepare the official OmniMMI prefix clips first.')
                    source = Video(clip)
                indices = author_indices(source.frame_count, source.fps)
                frames = await asyncio.to_thread(source.sample_indices, indices)
                frames = [dict(f, image=jpeg_pixels(f['image'], cap=True)) for f in frames]
                now = source.duration
                q = request_text(case, turn, answers, agent_mode=True)
                state = QuestionState(q, now, max_frames=len(frames), question_id=f"{case['id']}:{turn}")
                pool = FramePool(len(frames), fps=1.0)
                out = await agent.step(frames, state, observation_time=now, frame_pool=pool)
                response = out['answer']
                rounds.append(dict(time=now, response=response, output=out))
                answers.append(response)
        record = dict(id=case['id'], task=task, status='ok', rounds=rounds)
        save_json(saved, record)
        record['scores'] = [await score_case(case, rounds, judge)]
        return record

    questions, history, answers, rounds = [], [], [], []
    if task == 'pa':
        questions.append(dict(time=0, text=request_text(case)))
    for turn, now in enumerate(ends):
        if task == 'pa':
            stride = max(1, round(video.fps))
            indices = [i * stride for i in range(max(0, turn - 31), turn + 1)]
            frames = await asyncio.to_thread(video.sample_indices, indices)
            frames = [dict(f, time=f['index'] / video.fps, image=pa_image(f['image'])) for f in frames]
        else:
            source = video
            if task in {'md', 'sg'}:
                clip = Path(case['video']).parents[1] / 'clips' / f"{Path(case['video']).stem}_{int(now)}.mp4"
                if not clip.exists():
                    raise FileNotFoundError(f'{clip}: prepare the official OmniMMI prefix clips first.')
                source = Video(clip)
            indices = author_indices(source.frame_count, source.fps)
            frames = await asyncio.to_thread(source.sample_indices, indices)
            frames = [dict(f, image=resize(jpeg_pixels(f['image'], cap=task != 'si'),
                        mode='standard' if task == 'si' else 'none')) for f in frames]
            now = source.duration
            questions.append(dict(time=now, text=request_text(case, turn, answers)))
        delivery = [f['time'] for f in frames]
        delivery[-1] = now
        if task == 'pa':
            messages = pa_messages(frames, delivery, questions, history,
                SYSTEM_PROMPT.rstrip() + '\n\nTask requirements:\n' + PA_INSTRUCTION)
        else:
            messages = sequential_messages(frames, delivery, questions, history)
        generated = await model.generate(messages)
        response = response_body(generated)
        rounds.append(dict(time=now, response=response, output=generated))
        history.append(dict(time=now, raw_content=generated['raw_content']))
        answers.append(response)
        if task == 'pa' and response:
            break
    record = dict(id=case['id'], task=task, status='ok', rounds=rounds)
    save_json(saved, record)
    record['scores'] = [await score_case(case, rounds, judge)]
    return record


def aggregate(records, expected):
    result = summary(records, expected)
    tasks = result['by_task']
    result['Overall'] = sum(tasks[t]['score'] for t in TASK_FILES) / 5 if all(
        t in tasks and tasks[t]['score'] is not None for t in TASK_FILES) else None
    return result


async def run(args):
    return await execute(args, 'omnimmi', load_cases(args.data_root), evaluate_case, aggregate)
