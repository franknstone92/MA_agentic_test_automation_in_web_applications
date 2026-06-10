import os
import json
import re
import csv
from pathlib import Path
import pandas as pd

# ROOT_DIR = "PetClinic_BrowserObserverConfiguration"
# ROOT_DIR = "PetClinic_BrowserOnlyConfiguration"
ROOT_DIR = "results/PetClinic_BrowserOnlyConfiguration_FULLRUN_gpt_4o"
# ROOT_DIR = "PetClinic_FourAgentConfiguration_STATE"


OUTPUT_CSV = "llm_agent_metrics.csv"


def parse_run_folder_name(folder_name):
    """
    Expected format:
    testID_model_YYYYMMDD_HHMMSS

    Model may contain underscores.
    We therefore split from the right into 3 parts:
        [testID_model, YYYYMMDD, HHMMSS]
    Then split testID from model once from the left.
    """

    try:
        left_part, date_part, time_part = folder_name.rsplit("_", 2)
    except ValueError:
        raise ValueError(f"Unexpected folder format: {folder_name}")
    
    # Try to pop iteration off the end of left_part
    try:
        candidate_left, iteration_part = left_part.rsplit("_", 1)
        test_iteration = int(iteration_part)
        left_part = candidate_left  # only update if iteration was valid
    except ValueError:
        test_iteration = 0  # no iteration in folder name

    # Extract testID and model
    first_underscore = left_part.find("_")
    if first_underscore == -1:
        raise ValueError(f"Unexpected folder format: {folder_name}")

    test_id = left_part[:first_underscore]
    model = left_part[first_underscore + 1:]

    timestamp = f"{date_part}_{time_part}"

    return test_id, test_iteration, model, timestamp


def count_browser_steps(run_path):
    """
    Counts step_n_m.png files (browser agent steps).
    """
    step_pattern = re.compile(r"step_\d+_\d+\.png$")
    count = 0

    for root, _, files in os.walk(run_path):
        for f in files:
            if step_pattern.match(f):
                count += 1

    return count

def claimed_success(messages: list) -> bool:
    if not messages:
        return False
    last = messages[-1]
    content = last.get("content", "")
    return isinstance(content, str) and content.startswith("Stop execution (PASSED)")

def extract_metrics_from_json(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    storage = data.get("storage", {})

    # Iterations
    iterations = storage.get("iterations", 0)

    # Elapsed time
    elapsed_time_s = storage.get("elapsed_time_s", 0)

    # Action history length
    action_history = storage.get("action_history", [])
    num_actions = len(action_history)

    # Token usage aggregation
    token_usage = storage.get("token_usage", [])
    sum_prompt_tokens = 0
    sum_completion_tokens = 0
    sum_total_tokens = 0

    for entry in token_usage:
        usage = entry.get("usage", {})
        sum_prompt_tokens += usage.get("prompt_tokens", 0)
        sum_completion_tokens += usage.get("completion_tokens", 0)
        sum_total_tokens += usage.get("total_tokens", 0)

    # Tool calls count
    messages = data.get("messages", [])
    num_tool_calls = 0

    for msg in messages:
        # OpenAI format tool call
        if msg.get("role") == "assistant" and "tool_calls" in msg:
            num_tool_calls += len(msg["tool_calls"])


    success = 1 if claimed_success(messages) else 0

    return {
        "iterations": iterations,
        "browser_steps": None,  # filled separately
        "elapsed_time_s": elapsed_time_s,
        "num_tool_calls": num_tool_calls,
        "num_actions": num_actions,
        "sum_prompt_tokens": sum_prompt_tokens,
        "sum_completion_tokens": sum_completion_tokens,
        "sum_total_tokens": sum_total_tokens,
        "claimed_success": success,
    }

def parse_summary_file(summary_path):
    """
    Parses summary.txt Markdown table.
    Returns dict:
        { run_id: {success, claimed_success, comment} }
    """

    summary_data = {}

    if not os.path.exists(summary_path):
        return summary_data

    with open(summary_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()

        # Skip header and separator
        if not line.startswith("|"):
            continue
        if "---" in line:
            continue
        if "RUN" in line:
            continue

        # Split Markdown row
        parts = [p.strip() for p in line.strip("|").split("|")]

        if len(parts) < 4:
            continue

        run_id = parts[0]
        success = parts[1].lower() == "true" or parts[1].lower() == "true~"
        claimed_success = parts[2].lower() == "true"
        comment = parts[3]

        summary_data[run_id] = {
            "success": success,
            "claimed_success": claimed_success,
            "comment": comment,
        }

    return summary_data

def compute_aggregate_summary(rows, group_by, output_path):
    """
    Compute aggregate metrics grouped by one or more columns (group_by).
    Writes a CSV with TPR, TNR, FPR, FNR, and averages of numeric metrics.

    Parameters:
        rows: list of dicts (detailed run metrics)
        group_by: list of columns to group by, e.g., ["testID"], ["model"], ["testID","model"]
        output_path: path to save the CSV
    """
    df = pd.DataFrame(rows)

    # Ensure boolean columns
    df["success"] = df["success"].astype(bool)
    df["claimed_success"] = df["claimed_success"].astype(bool)

    summary_rows = []

    for group_keys, group in df.groupby(group_by):
        TP = ((group["claimed_success"] == True) & (group["success"] == True)).sum()
        TN = ((group["claimed_success"] == False) & (group["success"] == False)).sum()
        FP = ((group["claimed_success"] == True) & (group["success"] == False)).sum()
        FN = ((group["claimed_success"] == False) & (group["success"] == True)).sum()

        TPR = TP / (TP + FN) if (TP + FN) > 0 else None
        TNR = TN / (TN + FP) if (TN + FP) > 0 else None
        FPR = FP / (FP + TN) if (FP + TN) > 0 else None
        FNR = FN / (FN + TP) if (FN + TP) > 0 else None

        summary_row = {}

        # If multiple group keys, map them correctly
        if isinstance(group_keys, tuple):
            for i, col in enumerate(group_by):
                summary_row[col] = group_keys[i]
        else:
            summary_row[group_by[0]] = group_keys

        summary_row.update({
            "TPR": TPR,
            "TNR": TNR,
            "FPR": FPR,
            "FNR": FNR,
            "avg_iterations": group["iterations"].mean(),
            "avg_browser_steps": group["browser_steps"].mean(),
            "avg_elapsed_time_s": group["elapsed_time_s"].mean(),
            "avg_num_tool_calls": group["num_tool_calls"].mean(),
            "avg_num_actions": group["num_actions"].mean(),
            "avg_sum_prompt_tokens": group["sum_prompt_tokens"].mean(),
            "avg_sum_completion_tokens": group["sum_completion_tokens"].mean(),
            "avg_sum_total_tokens": group["sum_total_tokens"].mean(),
        })

        summary_rows.append(summary_row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_path, index=False)
    print(f"Aggregate summary CSV written to {output_path}")


def main():
    rows = []

    summary_path = os.path.join(ROOT_DIR, "summary.txt")
    summary_data = parse_summary_file(summary_path)

    for entry in os.scandir(ROOT_DIR):
        if not entry.is_dir():
            continue

        run_folder = entry.name
        run_path = entry.path

        try:
            test_id, test_iteration, model, timestamp = parse_run_folder_name(run_folder)
        except Exception:
            print(f"Skipping folder with unexpected format: {run_folder}")
            continue

        json_path = os.path.join(run_path, "agent_context.json")
        if not os.path.exists(json_path):
            print(f"No agent_context.json found in {run_folder}")
            continue

        metrics = extract_metrics_from_json(json_path)
        metrics["browser_steps"] = count_browser_steps(run_path)

        # Merge summary data
        summary_entry = summary_data.get(run_folder, {})
        success = summary_entry.get("success")
        claimed_success = metrics.get("claimed_success", 0)
        comment = summary_entry.get("comment")

        row = {
            "testID": test_id,
            "test_iteration": test_iteration,
            "model": model,
            "timestamp": timestamp,
            "success": success,
            "claimed_success": claimed_success,
            "comment": comment,
            "configuration": ROOT_DIR,
            **metrics,
        }

        rows.append(row)
        rows.sort(key=lambda r: (r["testID"], r["test_iteration"]))

    # Write CSV
    fieldnames = [
        "testID",
        "test_iteration",
        "model",
        "timestamp",
        "success",
        "claimed_success",
        "comment",
        "iterations",
        "browser_steps",
        "elapsed_time_s",
        "num_tool_calls",
        "num_actions",
        "sum_prompt_tokens",
        "sum_completion_tokens",
        "sum_total_tokens",
        "configuration"
    ]

    with open(ROOT_DIR + "/" + OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"CSV written to {OUTPUT_CSV}")

    compute_aggregate_summary(rows, ["testID", "model"], os.path.join(ROOT_DIR, "llm_agent_summary_test_model.csv"))

    compute_aggregate_summary(rows, ["testID"], os.path.join(ROOT_DIR, "llm_agent_summary_test.csv"))

    compute_aggregate_summary(rows, ["model"], os.path.join(ROOT_DIR, "llm_agent_summary_model.csv"))

    compute_aggregate_summary(rows, ["configuration"], os.path.join(ROOT_DIR, "llm_agent_summary_configuration.csv"))


if __name__ == "__main__":
    main()
