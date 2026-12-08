import json
import re
import pandas as pd
from pathlib import Path

# Root (Mote:1) JSON metrics line, e.g. "[Mote:1] {"node":"...", ...}".
_ROOT_JSON_PATTERN = re.compile(r'\[Mote:1\].*?(\{.*?\})')


def read_root_records(cooja_log_input: Path) -> list[dict]:
    """Extract the root's per-node JSON metric records from a COOJA testlog.

    Each record is one metrics report received by the root (Mote:1) from a
    sensor node, carrying the node and time columns the firmware names. Lines that
    are not root JSON, or that fail to parse, are skipped.
    """
    rows: list[dict] = []
    with cooja_log_input.open(encoding="utf-8") as f:
        for line in f:
            m = _ROOT_JSON_PATTERN.search(line)
            if not m:
                continue
            try:
                rows.append(json.loads(m.group(1)))
            except json.JSONDecodeError:
                continue
    return rows


def cooja_log_to_csv(
    cooja_log_input: Path,
    csv_output: Path,
    node_col: str = "node",
    time_col: str = "root_time_now",
) -> pd.DataFrame:
    """Write the root's records as CSV, sorted by node and time.

    ``node_col`` and ``time_col`` are the firmware's (its manifest names them);
    without both columns the rows keep the order the root printed them in.
    """
    rows = read_root_records(cooja_log_input)

    # -------------------------- DataFrame bruto --------------------------------
    df = pd.DataFrame(rows)

    if df.empty:
        # No report reached the root. pandas would write one blank line, which
        # is not empty by size and cannot be read back; an empty file is the
        # answer the reader expects.
        csv_output.write_text("")
        return df

    if {node_col, time_col} <= set(df.columns):
        df.sort_values([node_col, time_col], inplace=True)

    df.to_csv(csv_output, index=False)
    return df
