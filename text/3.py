import argparse
import json
import os
import re
import time
from pathlib import Path

import requests
from tqdm import tqdm


ROOT = Path(r"c:\Users\zc\Desktop\MuMA-ToM")
RAW_ACTION_FILE = ROOT / "text" / "action_extracted_1.json"
CLEANED_ACTION_FILE = ROOT / "text" / "action_extracted_1_cleaned.json"
TEXT_FILE = ROOT / "Files" / "texts.json"
QUESTION_FILE = ROOT / "Files" / "questions.json"
DEFAULT_OUTPUT = ROOT / "text" / "track2-3.json"

DEFAULT_API_KEY = ""
API_KEY = os.getenv("DASHSCOPE_API_KEY", DEFAULT_API_KEY)
MODEL_NAME = os.getenv("MUMA_MODEL_NAME", "qwen3.6-plus")
API_URL = os.getenv("MUMA_API_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions")

MAX_RETRIES = 3
TIMEOUT = 60
SUMMARY_MAX_TOKENS = 260
LATENT_MAX_TOKENS = 220
SCORE_MAX_TOKENS = 220
DECISION_MAX_TOKENS = 180
QUESTION_LIMIT = 20
DETAIL_TEXT_LIMIT = 400
TIE_MARGIN = 5

OBS_NOISE_PREFIX = re.compile(r"^(Meanwhile|Any|Do|At|As|Have|While|She|He)\b", re.IGNORECASE)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_default_action_file():
    if CLEANED_ACTION_FILE.exists():
        return CLEANED_ACTION_FILE
    return RAW_ACTION_FILE


def normalize_action_payload(action_data):
    if not isinstance(action_data, dict):
        return {}

    if "episodes" in action_data and isinstance(action_data["episodes"], dict):
        normalized = {}
        for video_id, episode in action_data["episodes"].items():
            if not isinstance(episode, dict):
                continue
            normalized[video_id] = {
                "actions_list": episode.get("cleaned_actions_list", episode.get("actions_list", [])),
                "observations": episode.get("cleaned_observations", episode.get("observations", [])),
            }
        return normalized

    return action_data


def truncate_text(text, limit=DETAIL_TEXT_LIMIT):
    text = str(text)
    return text[:limit] + ("..." if len(text) > limit else "")


def normalize_text(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def reconstruct_initial_state(text_desc, actions_list):
    initial_facts = []

    for act in actions_list:
        match = re.search(r"grabs the (\w+) from the (\w+)", act, re.IGNORECASE)
        if match:
            obj, loc = match.group(1), match.group(2)
            fact = f"The {obj} was initially located in/on the {loc}."
            if fact not in initial_facts:
                initial_facts.append(fact)

    text_match = re.search(r"found the (\w+) (?:inside|in|on) the (\w+)", str(text_desc), re.IGNORECASE)
    if text_match:
        obj, loc = text_match.group(1), text_match.group(2)
        fact = f"The {obj} was initially located in/on the {loc}."
        if fact not in initial_facts:
            initial_facts.append(fact)

    return " ".join(initial_facts) if initial_facts else "No specific initial locations found."


def summarize_actions(actions_list, max_items=18):
    cleaned = []
    for item in actions_list:
        item = normalize_text(item)
        if item:
            cleaned.append(item)
    if not cleaned:
        return "No reliable structured actions."
    if len(cleaned) > max_items:
        return " -> ".join(cleaned[:max_items]) + " -> ..."
    return " -> ".join(cleaned)


def summarize_observations(obs_list, max_items=10):
    kept = []
    for item in obs_list:
        item = normalize_text(item)
        if not item or OBS_NOISE_PREFIX.search(item):
            continue
        if item not in kept:
            kept.append(item)
    if not kept:
        return "No reliable environment hints."
    return ", ".join(kept[:max_items])


def full_narrative(text_desc):
    text_desc = str(text_desc)
    if text_desc.startswith("b'") and text_desc.endswith("'"):
        text_desc = text_desc[2:-1]
    return normalize_text(text_desc)


def parse_options(question_text):
    options = {}
    for line in str(question_text).splitlines():
        match = re.match(r"^([ABC])\)\s*(.*)$", line.strip())
        if match:
            options[match.group(1)] = match.group(2).strip()
    return options


def get_question_polarity(question):
    return "least" if "LEAST LIKELY" in question.upper() else "most"


def call_api(system_prompt, user_prompt, max_tokens):
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "top_p": 0.8,
        "max_tokens": max_tokens,
    }

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    for attempt in range(MAX_RETRIES):
        try:
            response = requests.post(
                API_URL,
                headers=headers,
                json=payload,
                timeout=TIMEOUT,
                proxies={"http": None, "https": None},
            )

            if response.status_code == 200:
                result = response.json()
                return result["choices"][0]["message"]["content"].strip()

            error_msg = response.text
            print(f"API call failed ({attempt + 1}/{MAX_RETRIES}): {response.status_code} - {error_msg}")

            if response.status_code == 400:
                return f"ERROR: API call failed - 400 - {error_msg[:500]}"

            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
            else:
                return f"ERROR: API call failed - {response.status_code} - {error_msg[:500]}"

        except Exception as exc:
            print(f"Network error ({attempt + 1}/{MAX_RETRIES}): {str(exc)}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
            else:
                return f"ERROR: {str(exc)}"

    return "ERROR: Max retries exceeded"


def parse_json_response(raw_text, required_keys):
    text = str(raw_text).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None

    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None

    if all(key in data for key in required_keys):
        return data
    return None


def repair_json_response(raw_text, required_keys, max_tokens):
    repair_system = "You repair model outputs into valid JSON. Return JSON only."
    repair_user = (
        "Convert the following output into a valid JSON object with exactly these keys: "
        f"{', '.join(required_keys)}.\n\nOutput:\n{raw_text}"
    )
    repaired = call_api(repair_system, repair_user, max_tokens)
    return parse_json_response(repaired, required_keys)


def extract_summary(context):
    system_prompt = """
You are preparing one compact latent-evidence scene summary for a multiple-choice Theory-of-Mind question.

Rules:
- Use the narrative as the primary evidence source.
- Use initial state, observed actions, and environment only as support.
- Stay neutral and evidence-grounded.
- Do not classify the question into a named category.
- Instead, extract evidence that could support belief, social intent, or goal inference in one shared format.
- Record what was said, what was later checked, and what outcome followed.
- Pay special attention to whether spoken guidance was later verified, and whether that verification succeeded or failed.
- Pay special attention to whether the question assumes the speaker knew the relevant location or container contents.
- If the speaker is assumed knowledgeable and later guidance is checked, preserve that relation clearly for later compatibility scoring.

Return JSON only with exactly these keys:
- agents
- target_object
- key_locations
- speech_or_key_action
- eventual_outcome
- belief_evidence
- intent_evidence
- goal_inference_evidence
- constraints_from_question

Each value must be a short string.
""".strip()

    user_prompt = f"""
Context:
Initial state: {context['initial_state']}
Environment: {context['observations']}
Observed actions: {context['action_str']}
Full narrative: {context['narrative']}
Question: {context['question']}
""".strip()

    required_keys = [
        "agents",
        "target_object",
        "key_locations",
        "speech_or_key_action",
        "eventual_outcome",
        "belief_evidence",
        "intent_evidence",
        "goal_inference_evidence",
        "constraints_from_question",
    ]
    raw = call_api(system_prompt, user_prompt, SUMMARY_MAX_TOKENS)
    data = parse_json_response(raw, required_keys)
    if data is None:
        data = repair_json_response(raw, required_keys, SUMMARY_MAX_TOKENS)
    if data is None:
        data = {
            "agents": "unknown",
            "target_object": "unknown",
            "key_locations": "unknown",
            "speech_or_key_action": "unknown",
            "eventual_outcome": "unknown",
            "belief_evidence": "unknown",
            "intent_evidence": "unknown",
            "goal_inference_evidence": "unknown",
            "constraints_from_question": "unknown",
        }
    return data, raw


def extract_option_latent(question_text, option_key, option_text):
    system_prompt = """
You are converting one candidate option into a shared latent representation.

Rules:
- Do not name a question category.
- For every option, fill the same latent fields even if some are weak or implicit.
- Keep claims close to the option wording.
- If a field is not really asserted, summarize the nearest implied claim briefly.

Return JSON only with exactly these keys:
- option
- belief_claim
- social_intent_claim
- goal_inference_claim
- target_focus

Set option to only one of: A, B, C.
Each other value must be a short string.
""".strip()

    user_prompt = f"""
Question:
{question_text}

Candidate option:
{option_key}) {option_text}
""".strip()

    required_keys = [
        "option",
        "belief_claim",
        "social_intent_claim",
        "goal_inference_claim",
        "target_focus",
    ]
    raw = call_api(system_prompt, user_prompt, LATENT_MAX_TOKENS)
    data = parse_json_response(raw, required_keys)
    if data is None:
        data = repair_json_response(raw, required_keys, LATENT_MAX_TOKENS)
    if data is None:
        data = {
            "option": option_key,
            "belief_claim": option_text,
            "social_intent_claim": "unspecified",
            "goal_inference_claim": "unspecified",
            "target_focus": "unspecified",
        }
    return data, raw


def normalize_option_label(value):
    value = str(value).strip().upper()
    match = re.match(r"^([ABC])\b", value)
    return match.group(1) if match else ""


def build_option_scoring_prompts(context, option_key, option_text, summary, option_latent):
    system_prompt = """
You are scoring one candidate answer for a MuMA-ToM inverse-planning question.
Goal: estimate how compatible this option is with the full evidence.

Scoring semantics:
- Score from 0 to 100 where higher means more compatible with the evidence.
- Keep the same compatibility scale for BOTH MOST and LEAST questions.
- Do not reverse the meaning of the score for LEAST questions.

Unified latent scoring rules:
- Use the narrative as the primary evidence source.
- Compare the option's latent claims against one shared set of evidence fields.
- Check four things: belief consistency, social-intent consistency, goal-inference consistency, and outcome consistency.
- Prefer direct target-object evidence over distractor-based reasoning.
- Prefer causal interpretations supported by what was later checked or retrieved.
- Penalize claims that conflict with what the relevant speaker likely knew, observed, or implied at the key moment.
- If guidance is later checked and fails, reduce compatibility for options implying accurate helpful guidance.
- If guidance is later checked and succeeds, reduce compatibility for options implying sabotage or deliberate prevention.
- If the question assumes the speaker knew the relevant contents or location, treat a checked-but-false statement as stronger evidence for misleading intent than for help.
- Under hinder or misleading implications, a direct match between the uttered location and the speaker's true believed target location is often less compatible than a mismatch.
- Do not classify the question into a named category and do not switch reasoning templates.

Return JSON only with exactly these keys:
- option
- score
- reason

Set option to only one of: A, B, C.
Keep reason under 18 words.
""".strip()

    user_prompt = f"""
Question:
{context['question']}

Selection target:
{context['polarity']}

Candidate option:
{option_key}) {option_text}

Option latent representation:
{json.dumps(option_latent, ensure_ascii=False)}

Scene summary:
{json.dumps(summary, ensure_ascii=False)}

Additional context:
Initial state: {context['initial_state']}
Observed actions: {context['action_str']}
Environment: {context['observations']}
Full narrative: {context['narrative']}
""".strip()

    return system_prompt, user_prompt


def score_option(context, option_key, option_text, summary, option_latent):
    required_keys = ["option", "score", "reason"]
    system_prompt, user_prompt = build_option_scoring_prompts(
        context,
        option_key,
        option_text,
        summary,
        option_latent,
    )
    raw = call_api(system_prompt, user_prompt, SCORE_MAX_TOKENS)
    data = parse_json_response(raw, required_keys)
    if data is None:
        data = repair_json_response(raw, required_keys, SCORE_MAX_TOKENS)
    if data is None:
        data = {"option": option_key, "score": 50, "reason": "unclear"}

    try:
        data["score"] = max(0, min(100, int(float(data["score"]))))
    except (TypeError, ValueError):
        data["score"] = 50

    parsed_option = normalize_option_label(data.get("option", ""))
    data["option"] = parsed_option if parsed_option else option_key
    data["reason"] = truncate_text(data.get("reason", "unclear"), 120)
    return data, raw


def build_final_decision_from_scores(option_scores, polarity):
    reverse = polarity == "most"
    ranked = sorted(option_scores, key=lambda item: (item["score"], item["option"]), reverse=reverse)
    winner = ranked[0]["option"]

    labels = {item["option"]: "I" for item in option_scores}
    if polarity == "most":
        labels[winner] = "C"
    else:
        for key in labels:
            labels[key] = "C"
        labels[winner] = "I"

    response = "\n".join(
        [
            f"A: {labels.get('A', 'I')}",
            f"B: {labels.get('B', 'I')}",
            f"C: {labels.get('C', 'I')}",
            f"ANSWER: {winner}",
        ]
    )
    return response, winner


def needs_adjudication(option_scores, polarity):
    ranked = sorted(option_scores, key=lambda item: item["score"], reverse=(polarity == "most"))
    if len(ranked) < 2:
        return False
    return abs(ranked[0]["score"] - ranked[1]["score"]) <= TIE_MARGIN


def adjudicate_if_needed(context, polarity, summary, option_scores):
    if not needs_adjudication(option_scores, polarity):
        final_response, winner = build_final_decision_from_scores(option_scores, polarity)
        return final_response, winner, False, ""

    system_prompt = f"""
You are performing a final unified latent adjudication for a Theory-of-Mind multiple-choice question.

Selection target: {polarity.upper()}

Rules:
- Use one common reasoning style regardless of how the option is phrased.
- Use the option scores as noisy evidence, not fixed truth.
- Scores always represent compatibility only.
- For MOST, choose the most compatible option.
- For LEAST, choose the least compatible option.
- Compare belief consistency, intent consistency, goal-inference consistency, and outcome consistency together.
- Prefer the option best supported by the concrete event sequence, knowledge state, and causal consequences.
- Give extra weight to checked outcomes when spoken guidance was later verified.
- If a knowledgeable speaker gives checked-but-false guidance, prefer misleading or preventing interpretations over helping interpretations.
- If guidance succeeds when checked, prefer accurate-help interpretations over sabotage interpretations unless stronger evidence contradicts them.
- When hinder or misleading intent is part of the option meaning, direct alignment between utterance and true believed target location is often less compatible than conflict.
- Do not reverse the meaning of compatibility during adjudication.

Return JSON only with exactly these keys:
- answer
- rationale
""".strip()

    user_prompt = f"""
Question:
{context['question']}

Scene summary:
{json.dumps(summary, ensure_ascii=False)}

Option scores:
{json.dumps(option_scores, ensure_ascii=False)}

Narrative:
{context['narrative']}
""".strip()

    required_keys = ["answer", "rationale"]
    raw = call_api(system_prompt, user_prompt, DECISION_MAX_TOKENS)
    data = parse_json_response(raw, required_keys)
    if data is None:
        data = repair_json_response(raw, required_keys, DECISION_MAX_TOKENS)

    winner = normalize_option_label(data.get("answer", "")) if data else ""
    if winner not in {"A", "B", "C"}:
        final_response, winner = build_final_decision_from_scores(option_scores, polarity)
        return final_response, winner, True, raw

    if polarity == "most":
        labels = {"A": "I", "B": "I", "C": "I"}
        labels[winner] = "C"
    else:
        labels = {"A": "C", "B": "C", "C": "C"}
        labels[winner] = "I"

    final_response = "\n".join(
        [
            f"A: {labels['A']}",
            f"B: {labels['B']}",
            f"C: {labels['C']}",
            f"ANSWER: {winner}",
        ]
    )
    return final_response, winner, True, raw


def extract_answer(raw_response, polarity):
    match = re.search(r"ANSWER\s*[:\-]?\s*([ABC])", str(raw_response), re.IGNORECASE)
    if match:
        return match.group(1).upper()

    target_mark = "I" if polarity == "least" else "C"
    labels = {}
    for key in ("A", "B", "C"):
        found = re.search(rf"^{key}\s*:\s*([CI])\b", str(raw_response), re.IGNORECASE | re.MULTILINE)
        if found:
            labels[key] = found.group(1).upper()
    if len(labels) == 3:
        candidates = [key for key, value in labels.items() if value == target_mark]
        if len(candidates) == 1:
            return candidates[0]
    return "NA"


def collect_question_rows(questions, limit, offset):
    all_rows = []
    for video_id, q_data in questions.items():
        for qid, question_text in q_data.get("questions", {}).items():
            all_rows.append(
                {
                    "id": f"{video_id}_{qid}",
                    "video_id": video_id,
                    "qid": qid,
                    "question_text": question_text,
                    "polarity": get_question_polarity(question_text),
                }
            )

    selected = all_rows[offset:]
    if limit is not None:
        selected = selected[:limit]
    return selected


def build_submission_row(row, pred_label):
    return {
        "scenario_id": int(row["video_id"]),
        "question_id": int(row["qid"]),
        "answer": pred_label,
    }


def save_report(output_path, report):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    os.replace(temp_path, output_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Hidden-latent MuMA-ToM runner with a shared scoring flow.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--question-limit", type=int, default=QUESTION_LIMIT)
    parser.add_argument("--question-offset", type=int, default=0)
    parser.add_argument("--action-file", default=str(resolve_default_action_file()))
    return parser.parse_args()


def main():
    args = parse_args()
    output_path = Path(args.output)
    action_path = Path(args.action_file)

    print(f"Loading data and using API: {MODEL_NAME} (3 hidden-latent run)...")

    try:
        actions = normalize_action_payload(load_json(action_path))
        texts = load_json(TEXT_FILE)
        questions = load_json(QUESTION_FILE)
    except Exception as exc:
        print(f"Loading failed: {exc}")
        return

    limit = None if args.question_limit <= 0 else args.question_limit
    question_rows = collect_question_rows(questions, limit, max(0, args.question_offset))

    results = []
    stats = {"adjudication_used": 0, "missing_action_rows": 0}

    with tqdm(total=len(question_rows), desc="Running", unit="q", colour="#00ff00") as pbar:
        for row in question_rows:
            video_id = row["video_id"]
            if video_id not in actions:
                stats["missing_action_rows"] += 1
                pbar.update(1)
                continue

            action_entry = actions[video_id]
            text_entry = texts.get(video_id, {})
            desc = text_entry.get("description", "") if isinstance(text_entry, dict) else str(text_entry)
            actions_list = action_entry.get("actions_list", []) if isinstance(action_entry, dict) else []
            obs_list = action_entry.get("observations", []) if isinstance(action_entry, dict) else []

            context = {
                "initial_state": reconstruct_initial_state(desc, actions_list),
                "observations": summarize_observations(obs_list),
                "action_str": summarize_actions(actions_list),
                "narrative": full_narrative(desc),
                "question": row["question_text"],
                "polarity": row["polarity"],
            }

            pbar.set_description(f"{row['id']} (hidden-latent, {row['polarity']})")

            summary, _summary_raw = extract_summary(context)

            options = parse_options(row["question_text"])
            option_scores = []
            for option_key in ("A", "B", "C"):
                option_text = options.get(option_key, "")
                option_latent, latent_raw = extract_option_latent(row["question_text"], option_key, option_text)
                score_data, score_raw = score_option(context, option_key, option_text, summary, option_latent)
                score_data["latent"] = option_latent
                score_data["latent_raw"] = truncate_text(latent_raw)
                score_data["raw"] = truncate_text(score_raw)
                option_scores.append(score_data)

            final_response, pred_label, adjudication_used, _adjudication_raw = adjudicate_if_needed(
                context,
                row["polarity"],
                summary,
                option_scores,
            )
            if adjudication_used:
                stats["adjudication_used"] += 1

            parsed_label = extract_answer(final_response, row["polarity"])
            if parsed_label in {"A", "B", "C"}:
                pred_label = parsed_label

            results.append(build_submission_row(row, pred_label))
            pbar.update(1)

    save_report(output_path, results)

    print(f"Output: {output_path}")
    print(f"Questions written: {len(results)}")
    print(f"Missing action rows skipped: {stats['missing_action_rows']}")
    print(f"Adjudication used: {stats['adjudication_used']}")


if __name__ == "__main__":
    main()
