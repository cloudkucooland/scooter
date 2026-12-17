import re
import sys
from pathlib import Path
import cv2

SKELETON = [
    ("left_ear", "left_eye"),
    ("left_eye", "nose"),
    ("nose", "right_eye"),
    ("right_eye", "right_ear"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
IMG_RE = re.compile(r"([^\s:]+\.png)\s+\(\d+x\d+")
BOX_RE = re.compile(r"at \[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]")
KP_RE = re.compile(r"^\s*.*?\b([a-z]+_[a-z]+|nose):\s*\(([-\d.]+),\s*([-\d.]+)\)\s*\[conf:\s*([\d.]+)%\]")


def resolve_image(raw_name: str, search_dirs: list[Path]) -> Path | None:
    p = Path(raw_name)
    if p.is_file():
        return p
    for d in search_dirs:
        candidate = d / p.name
        if candidate.is_file():
            return candidate
    return None


def render_detections(text: str, out_dir: Path, search_dirs: list[Path], min_conf: float = 25.0) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    current_img: Path | None = None
    frame = None
    keypoints: dict[str, tuple[int, int, float]] = {}
    saved_count = 0

    def flush() -> None:
        nonlocal saved_count
        if current_img and frame is not None:
            for a, b in SKELETON:
                if a in keypoints and b in keypoints:
                    xa, ya, ca = keypoints[a]
                    xb, yb, cb = keypoints[b]
                    if ca >= min_conf and cb >= min_conf:
                        cv2.line(frame, (xa, ya), (xb, yb), (0, 255, 255), 2)
            for name, (x, y, conf) in keypoints.items():
                if conf >= min_conf:
                    cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
                    cv2.putText(
                        frame,
                        f"{name} {conf:.0f}%",
                        (x + 5, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.35,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
            dest = out_dir / f"{current_img.stem}_pose.png"
            if cv2.imwrite(str(dest), frame):
                saved_count += 1
                print(f"Saved {dest}")
            else:
                print(f"Warning: failed to write {dest}", file=sys.stderr)

    for raw_line in text.splitlines():
        line = ANSI_RE.sub("", raw_line).strip()
        m_img = IMG_RE.search(line)
        if m_img:
            flush()
            keypoints = {}
            current_img = resolve_image(m_img.group(1), search_dirs)
            if current_img is None:
                print(f"Warning: could not locate image {m_img.group(1)}", file=sys.stderr)
                frame = None
            else:
                frame = cv2.imread(str(current_img))
                if frame is None:
                    print(f"Warning: could not read image {current_img}", file=sys.stderr)
            continue

        if frame is not None:
            m_box = BOX_RE.search(line)
            if m_box:
                x1, y1, x2, y2 = map(int, m_box.groups())
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 160, 0), 2)
                continue

            m_kp = KP_RE.match(line)
            if m_kp:
                name, x_s, y_s, c_s = m_kp.groups()
                keypoints[name] = (
                    round(float(x_s)),
                    round(float(y_s)),
                    float(c_s),
                )

    flush()
    return saved_count


if __name__ == "__main__":
    target_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./pose_vis")
    dirs = [
        Path.cwd(),
        Path.home(),
        Path("/srv/dev-disk-by-uuid-8f9154cd-b2ab-45f5-a952-0a549b45c433/scot"),
    ]
    raw_input = sys.stdin.read()
    count = render_detections(raw_input, target_dir, dirs)
    if count == 0:
        print(
            f"Warning: 0 images written (read {len(raw_input)} chars from stdin).",
            file=sys.stderr,
        )

