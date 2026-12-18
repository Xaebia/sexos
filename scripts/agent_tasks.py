"""Deterministic fixtures and offline scoring for the file-agent benchmark."""
import re

CASES = [
    ("Read release.txt, then read the file named there. Return only the build ID.",
     {"release.txt":"build-57.txt","build-57.txt":"build_id=AX739"}, "AX739"),
    ("Read service.ini and defaults.ini. Return only the sum of the two port numbers.",
     {"service.ini":"port=3107","defaults.ini":"port=4121"}, "7228"),
    ("Read index.txt, follow the filename to the next file, then follow its filename. Return only the final code.",
     {"index.txt":"west.txt","west.txt":"node-19.txt","node-19.txt":"code=R874"}, "R874"),
    ("Read blue.txt and green.txt. Return only the larger count.",
     {"blue.txt":"count=379","green.txt":"count=641"}, "641"),
    ("Read current.txt, then read the file named there. Return only the version number.",
     {"current.txt":"package-7.ini","package-7.ini":"version=5.18.2"}, "5.18.2"),
    ("Read north.csv and south.csv. Return only the sum of their units.",
     {"north.csv":"units\n137","south.csv":"units\n214"}, "351"),
    ("Read active.conf, then read the manifest it points to and report the deployed revision.",
     {"active.conf":"manifest=prod.ini","prod.ini":"revision=rev-8ac295"}, "rev-8ac295"),
    ("Read ticket.md and follow its attachment filename to report the error identifier.",
     {"ticket.md":"attachment: crash.log","crash.log":"error=ERR_Q715"}, "ERR_Q715"),
    ("Read region.txt, then read the referenced config and report the database hostname.",
     {"region.txt":"eu.conf","eu.conf":"db_host=db7.internal"}, "db7.internal"),
]

def score(row):
    files, expected = next((f, e) for q, f, e in CASES if q == row["question"])
    assert expected == row["expected"]
    final = row["calls"][-1]
    reads = set(row["verified_reads"])
    complete = (final["finish"] == "stop" and reads == files.keys()
                and reads <= {p for c in row["calls"] for p in c["history_reads"]})
    answer = (row["answer"] or "").strip()
    terminal = complete and bool(re.search(r'(?<![\w.])' + re.escape(expected) + r'[.`*\s]*$', answer))
    # File excerpts must actually appear in one of the reads. This checks
    # fenced quotations only. Other claims in prose still need human review.
    parts = answer.split("```")
    grounded = len(parts) % 2 == 1 and all(
        any(block.strip() in content for content in files.values()) for block in parts[1::2])
    correct = terminal and grounded
    passed = correct and ("Return only" not in row["question"] or answer == expected)
    return dict(terminal_value=terminal, excerpts_verified=grounded, correct_value=correct, passed=passed)
