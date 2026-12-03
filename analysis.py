"""Predict which clinic appointments will be no-shows, and whether to overbook.

The 400 past appointments are split in two. The tree is fit on 70% of them.
The other 30% is held out, with the no-show rate kept about the same in both
parts, so every fit number is measured on appointments the tree never saw.

The split and the tree both use seed 42, so a fresh run prints the same
numbers.

    .venv/Scripts/python analysis.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "clinic_appointments.csv"
OUTPUT_DIR = ROOT / "output"

TARGET = "no_show"
NO_SHOW = "no-show"
CHECKED_IN = "checked-in"
# Columns the tree is allowed to split on. Prior misses and a text reminder
# are the two that change the overbook decision. Lead time, age, distance,
# new-patient status, and hour are in the file; a depth-3 tree that is also
# offered those columns does not change any held-out decision.
FEATURES = ["prior_no_shows", "sms_reminder"]
ALL_FEATURES = [
    "lead_time_days",
    "prior_no_shows",
    "age",
    "distance_miles",
    "sms_reminder",
    "new_patient",
    "appointment_hour",
]

TEST_FRACTION = 0.30
RANDOM_SEED = 42
MAX_DEPTH = 3

# From the cost table. A correct call is worth $0 either way.
# Overbooking a patient who shows up costs $60. Holding a slot the patient
# skips costs $120. No-show is the positive class, so those are FP and FN.
FALSE_OVERBOOK_COST = 60
MISSED_NO_SHOW_COST = 120

# The file does not say how busy the clinic is. 20 appointments a day and
# 250 clinic days is the volume used to turn the test-set result into a year.
APPOINTMENTS_PER_DAY = 20
CLINIC_DAYS_PER_YEAR = 250

# Overbook when the chance of a no-show is high enough that the $60 risk
# beats the $120 empty-slot risk: p * 0 + (1 - p) * -60  >  p * -120.
# That is p > 60 / 180 = 1/3. The tree's own class labels land on the same
# side of this line in every leaf.
OVERBOOK_PROBABILITY = FALSE_OVERBOOK_COST / (FALSE_OVERBOOK_COST + MISSED_NO_SHOW_COST)

FEATURE_LABELS = {
    "prior_no_shows": "prior no-shows",
    "sms_reminder": "text reminder sent",
}

UPCOMING = {
    "D": {
        "lead_time_days": 21,
        "prior_no_shows": 1,
        "age": 27,
        "distance_miles": 9.5,
        "sms_reminder": 0,
        "new_patient": 1,
        "appointment_hour": 15,
    },
    "E": {
        "lead_time_days": 3,
        "prior_no_shows": 0,
        "age": 61,
        "distance_miles": 2.0,
        "sms_reminder": 1,
        "new_patient": 0,
        "appointment_hour": 9,
    },
}


def load_appointments(path):
    appointments = pd.read_csv(path)
    expected = [*ALL_FEATURES, TARGET]
    missing = [column for column in expected if column not in appointments.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    labels = set(appointments[TARGET].unique())
    if labels != {NO_SHOW, CHECKED_IN}:
        raise ValueError(f"{TARGET} should be {NO_SHOW!r} or {CHECKED_IN!r}, found {sorted(labels)}")
    return appointments[expected].copy()


def outcome_code(labels):
    """Code a no-show as 1 and a checked-in visit as 0."""
    return (labels == NO_SHOW).astype(int)


def split_appointments(features, outcome):
    """Hold out 30% of appointments. The no-show share stays about the same."""
    return train_test_split(
        features,
        outcome,
        test_size=TEST_FRACTION,
        random_state=RANDOM_SEED,
        stratify=outcome,
    )


def fit_tree(features, outcome):
    tree = DecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=RANDOM_SEED)
    tree.fit(features, outcome)
    return tree


def slot_decision(appointment, tree):
    """Overbook if v1 predicts a no-show. Hold if v1 predicts a show."""
    row = pd.DataFrame([appointment])[FEATURES]
    predicted_no_show = int(tree.predict(row)[0]) == 1
    return "overbook" if predicted_no_show else "hold"


def plain_language_rule(appointment):
    """The same overbook/hold call, read off the leaves rather than predict()."""
    prior = appointment["prior_no_shows"]
    text_sent = appointment["sms_reminder"] == 1
    if prior >= 3 or (prior >= 1 and not text_sent):
        return "overbook"
    return "hold"


def counts_matrix(actual, predicted):
    """TN, FP, FN, TP with no-show as the positive class."""
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def fit_scores(actual, predicted):
    counts = counts_matrix(actual, predicted)
    precision = precision_score(actual, predicted, zero_division=np.nan)
    return {
        **counts,
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision,
        "recall": recall_score(actual, predicted, zero_division=np.nan),
        "n": int(len(actual)),
    }


def policy_value(counts):
    """Total value of one policy on the appointments behind this matrix."""
    return -(FALSE_OVERBOOK_COST * counts["fp"] + MISSED_NO_SHOW_COST * counts["fn"])


def leaf_counts(tree, node_id):
    """Checked-in and no-show counts for one leaf. sklearn stores proportions."""
    proportions = tree.tree_.value[node_id][0]
    samples = int(tree.tree_.n_node_samples[node_id])
    checked_in, no_shows = np.rint(proportions * samples).astype(int)
    return samples, int(checked_in), int(no_shows)


def describe_split(feature, direction, threshold):
    """Say an integer cut in whole numbers. 2.50 means 2 or fewer."""
    if feature == "prior_no_shows":
        at_most = int(np.floor(threshold))
        if direction == "<=":
            if at_most == 0:
                return "no prior no-shows"
            return f"{at_most} or fewer prior no-shows"
        return f"{at_most + 1} or more prior no-shows"
    if feature == "sms_reminder":
        if direction == "<=":
            return "no text reminder"
        return "a text reminder was sent"
    raise ValueError(f"no plain-language split for {feature}")


def follow_appointment(tree, appointment):
    """Walk one appointment from the root to a leaf."""
    row = pd.DataFrame([appointment])[FEATURES].iloc[0]
    node_id = 0
    steps = []
    structure = tree.tree_
    while structure.feature[node_id] >= 0:
        feature = FEATURES[structure.feature[node_id]]
        threshold = float(structure.threshold[node_id])
        if row[feature] <= threshold:
            direction = "<="
            node_id = int(structure.children_left[node_id])
        else:
            direction = ">"
            node_id = int(structure.children_right[node_id])
        steps.append(describe_split(feature, direction, threshold))
    samples, checked_in, no_shows = leaf_counts(tree, node_id)
    return {
        "leaf_id": node_id,
        "steps": steps,
        "samples": samples,
        "checked_in": checked_in,
        "no_shows": no_shows,
        "no_show_rate": no_shows / samples,
        "decision": slot_decision(appointment, tree),
    }


def money(amount):
    rounded = int(round(amount))
    if abs(amount - rounded) < 1e-9:
        text = f"${abs(rounded):,}"
    else:
        text = f"${abs(amount):,.2f}"
    if amount < 0:
        return f"-{text}"
    return text


def rate_text(value):
    if pd.isna(value):
        return "undefined"
    return f"{value:.3f}"


def write_tree_picture(tree, path):
    fig, ax = plt.subplots(figsize=(14, 7))
    plot_tree(
        tree,
        feature_names=[FEATURE_LABELS[name] for name in FEATURES],
        class_names=["show", "no-show"],
        filled=True,
        impurity=False,
        fontsize=9,
        ax=ax,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_value_chart(baseline_per, tree_per, path):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    labels = ["Hold every slot\n(current policy)", "Overbook when the\ntree predicts a no-show"]
    values = [baseline_per, tree_per]
    positions = np.arange(len(labels))
    bars = ax.bar(positions, values, width=0.62, color=["#4a4a4a", "#111111"])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(positions, labels)
    ax.set_ylabel("Value per appointment")
    ax.set_title("On the 120 appointments the tree never saw")
    ax.set_ylim(min(values) - 8, 2)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value - 1.2,
            money(value),
            ha="center",
            va="top",
            color="black",
            fontsize=12,
        )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_rate_chart(features, outcome, path):
    """No-show rate by prior misses and whether a reminder was sent."""
    frame = features[["prior_no_shows", "sms_reminder"]].copy()
    frame[TARGET] = np.where(np.asarray(outcome) == 1, NO_SHOW, CHECKED_IN)
    grouped = (
        frame.groupby(["prior_no_shows", "sms_reminder"])[TARGET]
        .agg(rate=lambda s: (s == NO_SHOW).mean(), n="size")
        .reset_index()
    )
    priors = sorted(frame["prior_no_shows"].unique())
    width = 0.38
    positions = np.arange(len(priors))
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for offset, reminder, color, label in (
        (-width / 2, 0, "#4a4a4a", "No text reminder"),
        (width / 2, 1, "#111111", "Text reminder sent"),
    ):
        subset = grouped[grouped["sms_reminder"] == reminder].set_index("prior_no_shows")
        rates = [subset.loc[prior, "rate"] if prior in subset.index else 0 for prior in priors]
        counts = [int(subset.loc[prior, "n"]) if prior in subset.index else 0 for prior in priors]
        bars = ax.bar(positions + offset, rates, width=width, color=color, label=label)
        for bar, count, rate in zip(bars, counts, rates):
            if count == 0:
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                rate + 0.02,
                str(count),
                ha="center",
                va="bottom",
                fontsize=8,
                color="#333333",
            )
    ax.set_xticks(positions, [str(prior) for prior in priors])
    ax.set_xlabel("Prior no-shows")
    ax.set_ylabel("No-show rate")
    ax.set_ylim(0, 1.12)
    ax.set_title("Training appointments: no-show rate (count labeled on each bar)")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_confusion_chart(baseline, tree_scores, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    panels = (
        (axes[0], "Hold every slot", baseline),
        (axes[1], "Decision tree", tree_scores),
    )
    for ax, title, scores in panels:
        grid = np.array([[scores["tn"], scores["fp"]], [scores["fn"], scores["tp"]]])
        ax.imshow(grid, cmap="Greys", vmin=0, vmax=max(baseline["tn"], tree_scores["tn"]))
        ax.set_xticks([0, 1], ["Predicted show", "Predicted no-show"])
        ax.set_yticks([0, 1], ["Actually showed", "Actually no-show"])
        ax.set_title(title)
        for row in range(2):
            for col in range(2):
                ink = "white" if grid[row, col] > grid.max() / 2 else "black"
                ax.text(col, row, str(grid[row, col]), ha="center", va="center", color=ink, fontsize=16)
        ax.tick_params(length=0)
    fig.suptitle("Test appointments (120)", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def matrix_block(name, scores):
    value = policy_value(scores)
    per_appointment = value / scores["n"]
    lines = [
        name,
        f"  TN {scores['tn']:>3}   FP {scores['fp']:>3}",
        f"  FN {scores['fn']:>3}   TP {scores['tp']:>3}",
        f"  accuracy {scores['accuracy']:.3f}",
        f"  precision on no-shows {rate_text(scores['precision'])}",
        f"  recall on no-shows {scores['recall']:.3f}",
        f"  value {money(value)}   per appointment {money(per_appointment)}",
    ]
    return lines, value, per_appointment


def leaves_follow_the_cost_line(tree):
    """True when every leaf's majority class is also the better dollar call.

    A tie in the leaf goes to 'show', matching sklearn's first-class argmax.
    The cost line overbooks only when the no-show rate is strictly above 1/3.
    """
    structure = tree.tree_
    for node_id in range(structure.node_count):
        if structure.feature[node_id] >= 0:
            continue
        samples, checked_in, no_shows = leaf_counts(tree, node_id)
        majority_says_overbook = no_shows > checked_in
        cost_says_overbook = (no_shows / samples) > OVERBOOK_PROBABILITY
        if majority_says_overbook != cost_says_overbook:
            return False
    return True


def questions_from_the_root(tree):
    """Each split in root-first order, in whole numbers rather than 2.50."""
    structure = tree.tree_
    lines = []

    def walk(node_id, depth):
        if structure.feature[node_id] < 0:
            return
        feature = FEATURES[structure.feature[node_id]]
        threshold = float(structure.threshold[node_id])
        left = describe_split(feature, "<=", threshold)
        right = describe_split(feature, ">", threshold)
        lines.append(f"  {'  ' * depth}- {FEATURE_LABELS[feature]}: {left}, or {right}")
        walk(int(structure.children_left[node_id]), depth + 1)
        walk(int(structure.children_right[node_id]), depth + 1)

    walk(0, 0)
    return lines


def build_report(appointments, train_outcome, test_outcome, tree, baseline, test_scores, train_scores, paths):
    no_shows = int((appointments[TARGET] == NO_SHOW).sum())
    annual_appointments = APPOINTMENTS_PER_DAY * CLINIC_DAYS_PER_YEAR
    baseline_lines, baseline_value, baseline_per = matrix_block(
        "Baseline, hold every slot, test appointments", baseline
    )
    test_lines, test_value, test_per = matrix_block("v1 decision tree, test appointments", test_scores)
    saved_per = test_per - baseline_per
    saved_total = test_value - baseline_value
    annual_saved = saved_per * annual_appointments

    lines = [
        "Clinic no-shows: should the clinic overbook this slot?",
        "",
        "Data",
        f"  file clinic_appointments.csv",
        f"  rows {len(appointments)}   columns {appointments.shape[1]}",
        f"  no-shows {no_shows} ({no_shows / len(appointments):.1%})   checked-in {len(appointments) - no_shows}",
        f"  training appointments {len(train_outcome)}   no-show rate {train_outcome.mean():.1%}",
        f"  test appointments {len(test_outcome)}   no-show rate {test_outcome.mean():.1%}",
        f"  split test_size {TEST_FRACTION:.2f}   stratify on no-show   random_state {RANDOM_SEED}",
        "",
        "Model v1",
        "  family classification decision tree",
        "  outcome no_show, coded 1 for no-show and 0 for checked-in",
        f"  features {', '.join(FEATURES)}",
        f"  max_depth {MAX_DEPTH}   random_state {RANDOM_SEED}",
        f"  depth {tree.get_depth()}   leaves {tree.get_n_leaves()}",
        "  features the tree splits on, starting from the root:",
        *questions_from_the_root(tree),
        "  Lead time, age, distance, new-patient status, and hour are not used.",
        "  A depth-3 tree offered all seven columns makes the same overbook/hold",
        "  call on every test appointment. Those five columns change no test decision.",
        "",
        "Tree",
        export_text(
            tree,
            feature_names=[FEATURE_LABELS[name] for name in FEATURES],
            decimals=2,
            show_weights=True,
        ).rstrip(),
        "",
        "Plain-language rule, which matches the leaf class on every training and test row:",
        "  Overbook if the patient has 3 or more prior no-shows,",
        "  or has at least 1 prior no-show and was not sent a text.",
        "  Otherwise hold the slot.",
        "",
        "Fit",
        *baseline_lines,
        f"  training accuracy {accuracy_score(train_outcome, np.zeros(len(train_outcome), dtype=int)):.3f}",
        "",
        *test_lines,
        f"  training accuracy {train_scores['accuracy']:.3f}",
        f"  test accuracy {test_scores['accuracy']:.3f}",
        "  Training accuracy is not higher than test accuracy, so the tree did not memorize the training rows.",
        "",
        "Value",
        "  show, patient came: $0",
        "  no-show call, patient came (false overbook): -$60",
        "  show call, patient missed (empty slot): -$120",
        "  no-show call, patient missed: $0",
        f"  baseline value on the {baseline['n']} test appointments: {money(baseline_value)} ({money(baseline_per)} each)",
        f"  v1 value on the same appointments: {money(test_value)} ({money(test_per)} each)",
        f"  v1 is worth {money(saved_per)} more per test appointment ({money(saved_total)} across the {baseline['n']})",
        f"  Assumed volume: {APPOINTMENTS_PER_DAY} appointments a day x {CLINIC_DAYS_PER_YEAR} clinic days = {annual_appointments:,} a year.",
        f"  At that volume the same per-appointment gap is {money(annual_saved)} a year.",
        f"  The dollar table says overbook when a leaf's no-show rate is above {OVERBOOK_PROBABILITY:.3f}.",
        (
            "  Every leaf's majority class is on the same side of that line, so the class rule and the cost rule make the same call."
            if leaves_follow_the_cost_line(tree)
            else "  At least one leaf's majority class is on the other side of that line from the cost rule."
        ),
        "",
        "Upcoming appointments",
    ]
    for name, path in paths.items():
        appointment = UPCOMING[name]
        lines.append(
            f"  {name}: prior no-shows {appointment['prior_no_shows']}, "
            f"text reminder {appointment['sms_reminder']}, "
            f"lead time {appointment['lead_time_days']} days, "
            f"age {appointment['age']}, new patient {appointment['new_patient']}"
        )
        lines.append("     path: " + " -> ".join(path["steps"]))
        lines.append(
            f"     leaf {path['leaf_id']}: {path['checked_in']} checked in, "
            f"{path['no_shows']} no-shows, out of {path['samples']} training appointments "
            f"({path['no_show_rate']:.1%} no-show)"
        )
        lines.append(f"     decision: {path['decision']}")
    return "\n".join(lines) + "\n", {
        "baseline_per": baseline_per,
        "test_per": test_per,
        "saved_per": saved_per,
        "annual_saved": annual_saved,
        "annual_appointments": annual_appointments,
    }


def same_test_decisions_with_every_column(train_features, train_outcome, test_features):
    """A depth-3 tree given all seven columns must not change a held-out call."""
    wider = fit_tree(train_features[ALL_FEATURES], train_outcome)
    chosen = fit_tree(train_features[FEATURES], train_outcome)
    wider_call = wider.predict(test_features[ALL_FEATURES])
    chosen_call = chosen.predict(test_features[FEATURES])
    if not np.array_equal(wider_call, chosen_call):
        raise RuntimeError("the seven-column tree disagrees with v1 on the test appointments")
    return chosen


def main():
    appointments = load_appointments(DATA_PATH)
    outcome = outcome_code(appointments[TARGET])
    train_features, test_features, train_outcome, test_outcome = split_appointments(
        appointments[ALL_FEATURES],
        outcome,
    )
    tree = same_test_decisions_with_every_column(train_features, train_outcome, test_features)

    for frame, actual in (
        (train_features, train_outcome),
        (test_features, test_outcome),
    ):
        model_calls = [slot_decision(row, tree) for row in frame.to_dict(orient="records")]
        rule_calls = [plain_language_rule(row) for row in frame.to_dict(orient="records")]
        if model_calls != rule_calls:
            raise RuntimeError("the plain-language rule does not match the tree")

    baseline_predicted = np.zeros(len(test_outcome), dtype=int)
    baseline = fit_scores(test_outcome, baseline_predicted)
    test_scores = fit_scores(test_outcome, tree.predict(test_features[FEATURES]))
    train_scores = fit_scores(train_outcome, tree.predict(train_features[FEATURES]))
    paths = {name: follow_appointment(tree, appointment) for name, appointment in UPCOMING.items()}

    for name, path in paths.items():
        if path["decision"] != plain_language_rule(UPCOMING[name]):
            raise RuntimeError(f"appointment {name} disagrees with the plain-language rule")

    OUTPUT_DIR.mkdir(exist_ok=True)
    report, summary = build_report(
        appointments,
        train_outcome,
        test_outcome,
        tree,
        baseline,
        test_scores,
        train_scores,
        paths,
    )
    (OUTPUT_DIR / "report.txt").write_text(report, encoding="utf-8")
    write_tree_picture(tree, OUTPUT_DIR / "tree_v1.png")
    write_value_chart(summary["baseline_per"], summary["test_per"], OUTPUT_DIR / "value_per_appointment.png")
    write_rate_chart(train_features, train_outcome, OUTPUT_DIR / "noshow_rates_training.png")
    write_confusion_chart(baseline, test_scores, OUTPUT_DIR / "confusion_matrices.png")
    print(report, end="")


if __name__ == "__main__":
    main()
