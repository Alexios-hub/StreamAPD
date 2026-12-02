import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from PIL import Image

from streamapd.agent import (
    ChoicePrompt,
    FramePool,
    MODEL_PRESETS,
    QuestionState,
    StreamAgent,
    StreamAgentClient,
    TaskSpec,
    detect_preset,
    resolve_prompts,
)
from streamapd.agent.core import expand_media
from streamapd.agent.prompts import CONCISE_REVIEW_TASK, CONCISE_ROUTING_TASK
from streamapd.benchmarks.qa import ovo_prompt, routing_question, streaming_prompt
from streamapd.runtime import build_run_config, check_run_config


def make_frames(times, size=(64, 48)):
    return [
        {"image": Image.new("RGB", size, color=(int(t * 17) % 255, 40, 90)), "time": float(t)}
        for t in times
    ]


class FakeAgentClient:
    """Deterministic stub scripting choice decisions and free-form answers."""

    def __init__(self, choices=(), answers=()):
        self.choices = list(choices)
        self.answers = list(answers)
        self.calls = []

    def _next_choice(self, kind, frames_or_clips, messages, labels):
        self.calls.append((kind, frames_or_clips, messages, labels))
        if not self.choices:
            raise AssertionError(f"Unexpected choice call for labels={labels}")
        decision = self.choices.pop(0)
        if decision not in labels:
            raise AssertionError(f"Scripted {decision!r} not in {labels}")
        probs = {label: (0.9 if label == decision else 0.1 / max(1, len(labels) - 1)) for label in labels}
        return {"decision": decision, "probabilities": probs, "option_logits": probs}

    async def choose_messages(self, frames, messages, labels):
        return self._next_choice("choose_messages", frames, messages, labels)

    async def choose_clips(self, clips, messages, labels):
        return self._next_choice("choose_clips", clips, messages, labels)

    async def generate_messages(self, frames, messages):
        self.calls.append(("generate_messages", frames, messages, ()))
        if not self.answers:
            raise AssertionError("Unexpected generate_messages call")
        return self.answers.pop(0)

    async def close(self):
        return None


class PromptPresetTest(unittest.TestCase):
    def test_preset_detection_and_overrides(self):
        self.assertEqual(detect_preset(checkpoint="/models/Qwen3.5-9B"), "qwen3.5-9b")
        self.assertEqual(detect_preset(model="Qwen3.5-4B"), "qwen3.5-4b")
        self.assertEqual(detect_preset(checkpoint="Qwen/Qwen3-VL-4B-Instruct"), "qwen3-vl-4b")
        self.assertEqual(detect_preset(checkpoint="Qwen/Qwen3-VL-8B-Instruct"), "qwen3-vl-8b")
        self.assertEqual(detect_preset(checkpoint="Qwen/Qwen2.5-VL-7B-Instruct"), "qwen2.5-vl-7b")
        self.assertEqual(detect_preset(checkpoint="Qwen/Qwen2.5-VL-3B-Instruct"), "qwen2.5-vl-3b")
        self.assertEqual(detect_preset(checkpoint="OpenGVLab/InternVL3_5-8B"), "internvl3.5-8b")
        self.assertEqual(detect_preset(checkpoint="openbmb/MiniCPM-V-4_5"), "minicpm-v-4.5")
        self.assertEqual(detect_preset(checkpoint="unknown-model"), "default")

        _, q359 = resolve_prompts("qwen3.5-9b")
        self.assertEqual(q359.response_review.task, CONCISE_REVIEW_TASK)
        _, vl4 = resolve_prompts("qwen3-vl-4b")
        self.assertEqual(vl4.routing.task, CONCISE_ROUTING_TASK)

        # Custom JSON override file cleanly patches both string and ChoicePrompt fields.
        with TemporaryDirectory() as tmp:
            override_path = Path(tmp) / "custom_prompts.json"
            override_path.write_text(json.dumps({
                "answer_system": "Custom concise system prompt.",
                "routing": {
                    "task": "Custom routing task.",
                    "choices": ["Wait for the requested event.", "Answer right away."],
                },
            }))
            name, custom = resolve_prompts("qwen3.5-9b", prompt_file=override_path)
            self.assertEqual(name, "qwen3.5-9b+custom")
            self.assertEqual(custom.answer_system, "Custom concise system prompt.")
            self.assertIsInstance(custom.routing, ChoicePrompt)
            self.assertEqual(custom.routing.task, "Custom routing task.")
            # Unmodified preset fields remain intact.
            self.assertEqual(custom.response_review, MODEL_PRESETS["qwen3.5-9b"].response_review)

            bad_path = Path(tmp) / "bad.json"
            bad_path.write_text(json.dumps({"nonexistent_field": "x"}))
            with self.assertRaisesRegex(ValueError, "Unknown StreamAgent prompt field"):
                resolve_prompts("default", prompt_file=bad_path)

    def test_routing_question_strips_answer_formatting_only(self):
        br_sample = {"task": "EPM", "question": "Where did she leave the keys?", "options": ["Desk", "Sofa", "Bag", "Table"]}
        self.assertEqual(
            routing_question({"benchmark": "ovo", "task": "EPM", "question": ovo_prompt(br_sample)}),
            "Where did she leave the keys?",
        )
        crr_sample = {"task": "CRR", "question": "What color is the mug?"}
        self.assertEqual(
            routing_question({"benchmark": "ovo", "task": "CRR", "question": ovo_prompt(crr_sample)}),
            "What color is the mug?",
        )
        sb_q = {"question": "What tool is on the bench?", "options": ["Hammer", "Wrench", "Saw", "Pliers"]}
        self.assertEqual(
            routing_question({"benchmark": "streamingbench", "question": streaming_prompt(sb_q)}),
            "What tool is on the bench?",
        )


class ClientWireTest(unittest.IsolatedAsyncioTestCase):
    async def test_logprob_choice_and_media_cache(self):
        client = StreamAgentClient.__new__(StreamAgentClient)
        client.model = "qwen3.5-9b"
        client.option_ids = (32, 33, 34)
        client.answer_max_tokens = 512

        captured = []

        async def fake_post(payload):
            captured.append(payload)
            if payload.get("logprobs"):
                return {
                    "choices": [{
                        "message": {"content": "A"},
                        "logprobs": {"content": [{"top_logprobs": [
                            {"token": "token_id:32", "logprob": -0.1},
                            {"token": "token_id:33", "logprob": -2.0},
                        ]}]},
                    }]
                }
            return {"choices": [{"message": {"content": "  Diving save  "}}]}

        client.post = fake_post
        frames = make_frames([1.0, 2.0], size=(1600, 900))
        choice = await client.choose_messages(
            frames,
            [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "pick"}]}],
            ("wait_for_video", "answer_now"),
        )
        self.assertEqual(choice["decision"], "wait_for_video")
        self.assertGreater(choice["probabilities"]["wait_for_video"], 0.85)
        self.assertEqual(captured[0]["allowed_token_ids"], [32, 33])
        first_urls = [p["image_url"]["url"] for p in captured[0]["messages"][0]["content"] if p["type"] == "image_url"]
        second = expand_media([frames], [{"role": "user", "content": [{"type": "video"}]}])
        second_urls = [p["image_url"]["url"] for p in second[0]["content"] if p["type"] == "image_url"]
        self.assertEqual(first_urls, second_urls)

        text = await client.generate_messages(
            frames, [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "describe"}]}]
        )
        self.assertEqual(text, "Diving save")


class StreamAgentWorkflowTest(unittest.IsolatedAsyncioTestCase):
    async def test_immediate_answering_current_sufficient_and_history_retrieval(self):
        frames = make_frames(range(1, 13))
        # Case 1: Current 4 frames are sufficient -> answers directly from [9..12] without history calls.
        stub_fast = FakeAgentClient(choices=["answer_now", "sufficient"], answers=["A"])
        agent = StreamAgent(stub_fast)
        state = QuestionState("What is he holding right now?", 12.0)
        out = await agent.step(
            frames, state, "What is he holding right now?\nA. Cup\nB. Pen",
            observation_time=12.0, frame_pool=FramePool(64),
        )
        self.assertEqual(out["decision"], "Response")
        self.assertEqual(out["answer"], "A")
        self.assertEqual(out["selected_timestamps"], [9.0, 10.0, 11.0, 12.0])

        # Case 2: Current frames insufficient -> 2 historical segments scored -> segment 0 + current 4 frames merged.
        stub_hist = FakeAgentClient(
            choices=["answer_now", "insufficient", "provides_evidence", "no_evidence"],
            answers=["B"],
        )
        agent_hist = StreamAgent(stub_hist)
        state_hist = QuestionState("What did she pick up at the start?", 12.0)
        out_hist = await agent_hist.step(frames, state_hist, observation_time=12.0, frame_pool=FramePool(64))
        self.assertEqual(out_hist["decision"], "Response")
        self.assertEqual(out_hist["answer"], "B")
        self.assertEqual(out_hist["selected_timestamps"], [1.0, 2.0, 3.0, 4.0, 9.0, 10.0, 11.0, 12.0])

        # Case 3: Current frames insufficient & no historical segment selected -> full-pool fallback.
        stub_fb = FakeAgentClient(
            choices=["answer_now", "insufficient", "no_evidence", "no_evidence"],
            answers=["C"],
        )
        agent_fb = StreamAgent(stub_fb)
        state_fb = QuestionState("Count every jump across the clip.", 12.0)
        out_fb = await agent_fb.step(frames, state_fb, observation_time=12.0, frame_pool=FramePool(64))
        self.assertTrue(out_fb["history_fallback"])
        self.assertEqual(out_fb["selected_timestamps"], [float(t) for t in range(1, 13)])

    async def test_proactive_lifecycle_evidence_and_response_review(self):
        stub = FakeAgentClient(
            choices=[
                "wait_for_video",    # tick 1: routing (cached on state.route)
                "no_change",         # tick 1: initial readiness -> silent
                "collect_evidence",  # tick 2: initial readiness -> retain evidence, silent
                "answer",            # tick 3: initial readiness -> emit first answer (no review)
                "answer",            # tick 4: update readiness -> candidate generated
                "remain_silent",     # tick 4: post-generation review rejects duplicate -> Silence
                "answer",            # tick 5: update readiness -> new update generated
                "send",              # tick 5: post-generation review approves -> Response
            ],
            answers=[
                "Step 1: slicing tomatoes.",
                "Step 1: still slicing tomatoes.",
                "Step 2: pouring olive oil into the pan.",
            ],
        )
        agent = StreamAgent(stub, MODEL_PRESETS["qwen3.5-9b"], preset_name="qwen3.5-9b")
        state = QuestionState("Report each new cooking step as it begins.", 1.0)
        pool = FramePool(64, fps=1.0)

        # Tick 1 (t=2s): silent, no evidence retained.
        r1 = await agent.step(make_frames([1.0, 2.0]), state, observation_time=2.0, frame_pool=pool)
        self.assertEqual(r1["decision"], "Silence")
        self.assertEqual(state.route["decision"], "wait_for_video")
        self.assertEqual(len(state.evidence.timestamps), 0)

        # Tick 2 (t=3s): collect_evidence retains current window.
        r2 = await agent.step(make_frames([1.0, 2.0, 3.0]), state, observation_time=3.0, frame_pool=pool)
        self.assertEqual(r2["decision"], "Silence")
        self.assertEqual(list(state.evidence.timestamps), [1.0, 2.0, 3.0])

        # Tick 3 (t=4s): initial response emitted directly without review.
        r3 = await agent.step(make_frames([1.0, 2.0, 3.0, 4.0]), state, observation_time=4.0, frame_pool=pool)
        self.assertEqual(r3["decision"], "Response")
        self.assertEqual(r3["answer"], "Step 1: slicing tomatoes.")
        self.assertEqual([a["text"] for a in state.answers], ["Step 1: slicing tomatoes."])

        # Tick 4 (t=5s): duplicate candidate rejected by Response Review -> Silence, history unpolluted.
        calls_before_t4 = len(stub.calls)
        r4 = await agent.step(make_frames([1.0, 2.0, 3.0, 4.0, 5.0]), state, observation_time=5.0, frame_pool=pool)
        self.assertEqual(r4["decision"], "Silence")
        self.assertEqual(r4["answer"], "")
        self.assertEqual(r4["response_review"]["decision"], "remain_silent")
        self.assertEqual([a["text"] for a in state.answers], ["Step 1: slicing tomatoes."])
        # Incoming frames after first response are split into Earlier frames + New frames.
        update_msgs = stub.calls[calls_before_t4][2]
        text_blocks = [p["text"] for p in update_msgs[-1]["content"] if p["type"] == "text"]
        self.assertTrue(any("Earlier frames:" in t for t in text_blocks))
        self.assertTrue(any("New frames:" in t for t in text_blocks))

        # Tick 5 (t=6s): genuine state transition approved by Response Review -> Response.
        r5 = await agent.step(make_frames([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), state, observation_time=6.0, frame_pool=pool)
        self.assertEqual(r5["decision"], "Response")
        self.assertEqual(r5["answer"], "Step 2: pouring olive oil into the pan.")
        self.assertEqual(len(state.answers), 2)

    async def test_alert_once_stops_after_first_response_and_run_config_separates_modes(self):
        stub = FakeAgentClient(choices=["wait_for_video", "answer"], answers=["Hello!"])
        agent = StreamAgent(
            stub,
            task=TaskSpec(instruction="Watch for a wave and greet once.", mode="alert_once", direct_reply=True),
        )
        state = QuestionState("When they wave, greet them.", 0.0)
        pool = FramePool(64)

        first = await agent.step(make_frames([1.0]), state, observation_time=1.0, frame_pool=pool)
        self.assertEqual(first["decision"], "Response")
        self.assertEqual(first["answer"], "Hello!")
        calls_after_first = len(stub.calls)

        second = await agent.step(make_frames([1.0, 2.0]), state, observation_time=2.0, frame_pool=pool)
        self.assertEqual(second["decision"], "Silence")
        self.assertTrue(second["stopped_after_response"])
        self.assertEqual(len(stub.calls), calls_after_first)

        # Output directory run_config.json distinguishes StreamAPD from StreamAgent.
        with TemporaryDirectory() as tmp:
            apd_args = SimpleNamespace(benchmark="ovo", mode="apd", checkpoint="ckpt", model="m")
            agent_args = SimpleNamespace(
                benchmark="ovo", mode="agent", agent_preset="qwen3.5-9b", agent_prompts=None, checkpoint="ckpt", model="m"
            )
            check_run_config(tmp, build_run_config(apd_args))
            with self.assertRaisesRegex(ValueError, "another configuration"):
                check_run_config(tmp, build_run_config(agent_args))

    async def test_omnimmi_pa_agent_protocol(self):
        from streamapd.benchmarks import omnimmi

        sample_video = Path(__file__).resolve().parents[1] / "examples/goalkeeper_save.mp4"
        case = {
            "id": "omnimmi:pa:0",
            "task": "pa",
            "video": str(sample_video),
            "annotation": {"question": "Alert me when the goalkeeper makes a diving save.", "answer": [1.0, 3.0]},
        }
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "case0"
            dest.mkdir()
            stub = FakeAgentClient(
                choices=["wait_for_video", "no_change", "answer"],
                answers=["The goalkeeper makes a diving save."],
            )
            agent = StreamAgent(stub, MODEL_PRESETS["qwen3.5-9b"], preset_name="qwen3.5-9b")
            res = await omnimmi.evaluate_case(case, agent, None, dest)
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["scores"][0]["value"], 1.0)
            self.assertEqual(res["scores"][0]["first_response"], 2.0)
            # First call is Intent Router; second call is Readiness Check on 1 frame (<= 100352 pixels).
            self.assertEqual(stub.calls[0][3], ("wait_for_video", "answer_now"))
            self.assertEqual(stub.calls[1][3], ("no_change", "collect_evidence", "answer"))
            first_tick_frames = stub.calls[1][1][0]
            self.assertEqual(len(first_tick_frames), 1)
            self.assertLessEqual(first_tick_frames[0].width * first_tick_frames[0].height, 100352)

    def test_pyav_metadata_errors_fallback(self):
        from unittest.mock import patch
        from streamapd import media

        calls = []

        def fake_open(path, **kwargs):
            calls.append(kwargs)
            if "metadata_errors" in kwargs:
                raise TypeError("open() got an unexpected keyword argument 'metadata_errors'")
            return "container-ok"

        with patch.object(media.av, "open", side_effect=fake_open):
            self.assertEqual(media._open_container("/tmp/demo.mp4"), "container-ok")
        self.assertEqual(calls, [{"metadata_errors": "ignore"}, {}])


if __name__ == "__main__":
    unittest.main()
