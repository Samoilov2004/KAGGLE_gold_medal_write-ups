"""Build a Kaggle gold-solution catalog without third-party packages."""

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen
from xml.sax.saxutils import escape, quoteattr
from zipfile import ZIP_DEFLATED, ZipFile

CONFIG = {
    # Full catalog: 2022-01-01 through 2026-12-31, both inclusive.
    "start_date": "2022-01-01",
    "end_date": "2026-12-31",
    "workers": 4,
    "requests_per_second": 0.2,
    "rate_limit_cooldown_seconds": 180,
    "attempts": 4,
    "timeout_seconds": 25,
    "page_size": 100,
}

# Just example
DOMAINS = {"arc-prize-2026-arc-agi-3": "Reasoning"}
NOTES = {
    15486995: {
        "techniques": ("agent-harness", "world-model", "context-compaction"),
        "summary": (
            "LLM agent with a Python environment, optional world modeling "
            "and tools for inspecting game frames."
        ),
        "validation": (
            "Ablation suite of 21 official and 11 custom games. "
            "The authors calibrated it against semi-private results."
        ),
        "ablations": (
            "Removing the board image reduced score by 2.7 ± 1.6 points. "
            "Removing segmentation changed it by +0.7 ± 1.6 (95% CIs)."
        ),
    },
}

OUTPUT_ROOT = Path(__file__).resolve().parent
CACHE_DIR = Path.home() / ".cache" / "kaggle-gold-medal"

KAGGLE = "https://www.kaggle.com"
SERVICE = "competitions.CompetitionService/"
LEADERBOARD = "competitions.LeaderboardService/GetLeaderboard"
TOPIC = "discussions.DiscussionsService/GetForumTopicById"
CATEGORIES = {
    1: "Featured",
    2: "Research",
    3: "Recruitment",
    4: "Getting Started",
    5: "Masters",
    6: "Playground",
    7: "Analytics",
    8: "Community",
}
SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*\Z")


@dataclass(frozen=True)
class Competition:
    slug: str
    title: str
    deadline: date
    category: str
    domain: str
    metric: str
    description: str
    medals_allowed: str

    @property
    def url(self):
        return f"{KAGGLE}/competitions/{self.slug}"

    @property
    def folder(self):
        return f"competitions/{self.slug}"


@dataclass(frozen=True)
class Comment:
    comment_id: int
    parent_id: int | None
    depth: int
    author: str
    posted_at: str
    body: str


@dataclass(frozen=True)
class Solution:
    team_id: int
    team: str
    rank: int
    title: str
    source: str
    code: str
    body: str
    comments: tuple[Comment, ...]

    @property
    def filename(self):
        return f"team-{self.team_id}.md"

    @property
    def comments_filename(self):
        return f"team-{self.team_id}.comments.md"


def retry_after_seconds(header):
    """Parse Retry-After as delay-seconds or an HTTP date."""
    if not header:
        return None
    header = header.strip()
    if header.isascii() and header.isdecimal():
        return int(header)
    try:
        retry_at = parsedate_to_datetime(header)
        if retry_at.tzinfo is not None:
            return max(0, retry_at.timestamp() - time.time())
    except (ValueError, TypeError, OverflowError):
        pass
    return None


class RequestLimiter:
    """Space all request attempts and pause all workers on HTTP 429."""

    def __init__(self, path):
        self.path = path
        self.lock = Lock()
        self.interval = 1 / CONFIG["requests_per_second"]
        self.next_request = 0.0
        try:
            blocked_until = float(path.read_text())
        except (FileNotFoundError, ValueError):
            blocked_until = 0.0
        self.cooldown = time.monotonic() + max(0, blocked_until - time.time())

    def wait(self):
        while True:
            with self.lock:
                now = time.monotonic()
                delay = max(self.next_request, self.cooldown) - now
                if delay <= 0:
                    self.next_request = now + self.interval
                    return
            time.sleep(delay)

    def pause(self, seconds):
        with self.lock:
            self.cooldown = max(self.cooldown, time.monotonic() + seconds)
            remaining = max(0, self.cooldown - time.monotonic())
            write_text(self.path, str(time.time() + remaining))
        print(
            f"HTTP 429: all workers paused for {remaining:.0f}s",
            file=sys.stderr,
            flush=True,
        )


class KaggleClient:
    """Cache completed API calls independently of catalog export."""

    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        self.limiter = RequestLimiter(cache_dir / "cooldown")
        self.cache_locks = tuple(Lock() for _ in range(64))
        self.stats_lock = Lock()
        self.requests = 0
        self.successful_requests = 0
        self.cache_hits = 0

    def request(self, method, payload, *, use_cache=True):
        if not use_cache:
            return self.fetch(method, payload)
        # Keep the existing keys for cached leaderboards and topics.
        query = [method, payload, ""]
        key = sha256(json.dumps(query, sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / "responses" / f"{key}.json"
        lock = self.cache_locks[int(key[:2], 16) % len(self.cache_locks)]
        with lock:
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
            except (FileNotFoundError, ValueError):
                cached = None
            if isinstance(cached, dict) and not cached.get("error"):
                with self.stats_lock:
                    self.cache_hits += 1
                return cached
            result = self.fetch(method, payload)
            write_text(path, json.dumps(result, ensure_ascii=False))
            return result

    def fetch(self, method, payload):
        request = Request(
            f"{KAGGLE}/api/i/{method}",
            data=json.dumps(payload, separators=(",", ":")).encode(),
            headers={
                "Content-Type": "application/json",
                "User-Agent": "KaggleGoldMedal/1.0",
            },
        )
        for attempt in range(CONFIG["attempts"]):
            self.limiter.wait()
            with self.stats_lock:
                self.requests += 1
            retry_after = None
            rate_limited = False
            try:
                with urlopen(
                    request, timeout=CONFIG["timeout_seconds"]
                ) as response:
                    result = json.load(response)
                if not isinstance(result, dict) or result.get("error"):
                    raise RuntimeError(f"{method}: unexpected API response")
                if method == TOPIC and not isinstance(
                    result.get("forumTopic"), dict
                ):
                    raise RuntimeError(f"{method}: missing forumTopic")
                if method == SERVICE + "ListCompetitions" and not isinstance(
                    result.get("competitions"), list
                ):
                    raise RuntimeError(f"{method}: missing competitions")
                with self.stats_lock:
                    self.successful_requests += 1
                return result
            except HTTPError as error:
                error.close()
                if error.code not in {408, 429, 500, 502, 503, 504}:
                    raise
                retry_after = retry_after_seconds(
                    error.headers.get("Retry-After")
                )
                failure = error
                rate_limited = error.code == 429
                if rate_limited:
                    fallback = CONFIG["rate_limit_cooldown_seconds"]
                    self.limiter.pause(
                        fallback if retry_after is None else retry_after
                    )
            except (URLError, TimeoutError, ValueError) as error:
                failure = error
            if attempt + 1 == CONFIG["attempts"]:
                raise RuntimeError(f"{method}: {failure}") from failure
            if not rate_limited:
                time.sleep(2**attempt if retry_after is None else retry_after)


def discover(client):
    snapshot = client.cache_dir / "competition-catalog.json"
    try:
        previous = json.loads(snapshot.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        previous = {}
    token = ""
    seen = set()
    catalog = {}
    try:
        while True:
            response = client.request(
                SERVICE + "ListCompetitions",
                {"pageSize": CONFIG["page_size"], "pageToken": token},
                use_cache=False,
            )
            for item in response["competitions"]:
                catalog[str(item["id"])] = item
            token = response.get("nextPageToken")
            print(
                f"Catalog discovery: {len(catalog)} competitions",
                file=sys.stderr,
            )
            if not token:
                write_text(snapshot, json.dumps(catalog, ensure_ascii=False))
                return catalog.values(), False
            write_text(
                snapshot, json.dumps(previous | catalog, ensure_ascii=False)
            )
            if token in seen:
                raise RuntimeError("Kaggle returned a repeated page token")
            seen.add(token)
    except (OSError, RuntimeError, KeyError, ValueError):
        return (previous | catalog).values(), True


def competition_from(item):
    slug = item["competitionName"]
    if not SLUG.fullmatch(slug):
        raise ValueError(f"Invalid Kaggle competition slug: {slug!r}")
    segment = item.get("competitionHostSegmentId")
    medals = item.get("medalsAllowed")
    return Competition(
        slug=slug,
        title=item["title"],
        deadline=date.fromisoformat(item["deadline"][:10]),
        category=CATEGORIES.get(
            segment, f"Kaggle segment {segment}" if segment else ""
        ),
        domain=DOMAINS.get(slug, ""),
        metric=(item.get("evaluationAlgorithm") or {}).get("name", ""),
        description=item.get("briefDescription", ""),
        medals_allowed={True: "Yes", False: "No"}.get(medals, ""),
    )


def source_url(value):
    return urljoin(KAGGLE, value) if value else ""


def flatten_comments(messages, parent_id=None, depth=0):
    """Keep the original thread order and the parent of each reply."""
    for message in messages or ():
        comment_id = message["id"]
        author = message.get("author") or {}
        yield Comment(
            comment_id=comment_id,
            parent_id=parent_id,
            depth=depth,
            author=author.get("displayName") or "Unknown author",
            posted_at=message.get("postDate") or "",
            body=message.get("rawMarkdown") or message.get("content") or "",
        )
        yield from flatten_comments(
            message.get("replies"), comment_id, depth + 1
        )


def get_solution(client, team, entry):
    forum_id = team.get("writeUpForumTopicId")
    if not forum_id:
        return None
    response = client.request(
        TOPIC,
        {"forumTopicId": forum_id, "includeComments": True},
    )
    topic = response["forumTopic"]
    writeup = topic.get("writeUp") or {}
    if writeup.get("contentState") != "PUBLISHED":
        return None
    body = (writeup.get("message") or {}).get("rawMarkdown") or ""
    if not body.strip():
        return None
    source = source_url(team.get("solutionWriteUpUrl") or writeup.get("url"))
    source = source or f"{KAGGLE}/discussion/{forum_id}"
    code = next(
        (
            link["url"]
            for link in writeup.get("writeUpLinks", [])
            if link.get("url")
            and (
                link.get("kernelId")
                or urlsplit(link["url"]).hostname == "github.com"
            )
        ),
        "",
    )
    return Solution(
        entry["teamId"],
        team["teamName"],
        entry["rank"],
        writeup.get("title") or team["teamName"],
        source,
        source_url(code),
        body,
        tuple(flatten_comments(topic.get("comments"))),
    )


def collect(client, item):
    competition = competition_from(item)
    board = client.request(LEADERBOARD, {"competitionId": item["id"]})
    final = board.get("privateLeaderboard")
    if not final:
        return competition, [], []
    teams = {team["teamId"]: team for team in board.get("teams", [])}
    solutions = []
    errors = []
    for entry in final:
        if entry.get("medal") != "GOLD":
            continue
        try:
            solution = get_solution(client, teams[entry["teamId"]], entry)
            if solution:
                solutions.append(solution)
        except (KeyError, OSError, RuntimeError, ValueError) as error:
            errors.append(
                f"{competition.slug}, team {entry['teamId']}: {error}"
            )
    return competition, solutions, errors


def duration(seconds):
    return str(timedelta(seconds=round(seconds)))


def progress(done, total, start, label):
    elapsed = time.monotonic() - start
    eta = duration(elapsed * (total - done) / done) if done else "--"
    width = 24
    filled = done * width // total if total else width
    bar = "#" * filled + "-" * (width - filled)
    line = f"[{bar}] {done}/{total}  ETA {eta}  {label}"
    if sys.stderr.isatty():
        print(
            f"\r\033[K{line}",
            end="\n" if done == total else "",
            file=sys.stderr,
            flush=True,
        )
    else:
        print(line, file=sys.stderr, flush=True)


def md(value):
    return str(value).replace("|", r"\|").replace("\n", " ")


def link(label, target):
    return f"[{md(label)}]({target})"


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
        try:
            temp.write(data)
            temp.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_text(path, text):
    write_atomic(path, text.encode("utf-8"))


def comments_text(solution, local_archive):
    lines = [
        f"# Discussion: {solution.title}",
        "",
        link("Original discussion on Kaggle", solution.source),
        "",
    ]
    if not solution.comments:
        lines.append("Kaggle returned no comments.")
        return "\n".join(lines) + "\n"

    lines.extend([f"Comments and replies: {len(solution.comments)}", ""])
    if not local_archive:
        lines.extend(
            ["Read the full thread on Kaggle via the link above.", ""]
        )
    for comment in solution.comments:
        lines.extend(
            [
                f'<a id="comment-{comment.comment_id}"></a>',
                f"{'#' * min(comment.depth + 2, 6)} {md(comment.author)}",
                "",
                f"Posted: {comment.posted_at or 'Unknown'}",
            ]
        )
        if comment.parent_id is not None:
            parent = f"#comment-{comment.parent_id}"
            lines.append(
                f"Reply to {link(f'comment {comment.parent_id}', parent)}"
            )
        lines.append("")
        if local_archive:
            lines.extend([comment.body or "_No comment text returned._", ""])
    return "\n".join(lines).rstrip() + "\n"


def export(root, records, start, end, local_archive):
    headers = [
        "Competition",
        "Year",
        "Domain",
        "Kaggle category",
        "Final rank",
        "Team",
        "Write-up",
        "Code",
        "Key techniques",
    ]
    table = [
        "# Gold Solution Index",
        "",
        "[Repository guide](README.md) · "
        "[Competition catalog](competitions.md)",
        "",
        f"Competition deadlines from {start} through {end}.",
        "",
        "Confirmed final leaderboard gold with a published write-up. "
        "MIT applies to the project code. Third-party write-ups retain "
        "their original terms.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    solution_rows = [
        headers + ["Original", "Summary", "Validation", "Ablations"]
    ]
    competition_rows = [
        [
            "Competition",
            "Deadline",
            "Domain",
            "Kaggle category",
            "Medals allowed",
            "Metric",
            "Description",
            "Final leaderboard",
        ]
    ]
    for competition, solutions in records:
        if not solutions:
            continue
        card = f"{competition.folder}/README.md"
        leaderboard = competition.url + "/leaderboard"
        description = [
            f"# {competition.title}",
            "",
            competition.description,
            "",
            f"- Deadline: {competition.deadline}",
            f"- Category: {competition.category or 'Unspecified'}",
            f"- Domain: {competition.domain or 'Unspecified'}",
            f"- Metric: {competition.metric or 'Unspecified'}",
            f"- {link('Data', competition.url + '/data')}",
            f"- {link('Final leaderboard', leaderboard)}",
            "",
            "## Solutions",
            "",
        ]
        for solution in sorted(
            solutions, key=lambda row: (row.rank, row.team_id)
        ):
            relative = f"solutions/{solution.filename}"
            path = f"{competition.folder}/{relative}"
            write_text(root / path, solution.body)
            comments = f"solutions/{solution.comments_filename}"
            write_text(
                root / competition.folder / comments,
                comments_text(solution, local_archive),
            )
            entry = f"- #{solution.rank} {link(solution.team, relative)}"
            if solution.comments:
                label = f"Discussion ({len(solution.comments)})"
                entry += f" · {link(label, comments)}"
            description.append(entry)
            notes = NOTES.get(solution.team_id, {})
            tags = ", ".join(notes.get("techniques", ()))
            values = [
                competition.title,
                competition.deadline.year,
                competition.domain,
                competition.category,
                solution.rank,
                solution.team,
                path,
                solution.code,
                tags,
            ]
            solution_rows.append(
                values
                + [
                    solution.source,
                    notes.get("summary", ""),
                    notes.get("validation", ""),
                    notes.get("ablations", ""),
                ]
            )
            values[0] = link(
                competition.title.replace("[", "").replace("]", ""), card
            )
            values[6] = link("Markdown", path)
            values[7] = link("Code", solution.code) if solution.code else ""
            table.append("| " + " | ".join(map(md, values)) + " |")
        write_text(root / card, "\n".join(description) + "\n")
        competition_rows.append(
            [
                competition.title,
                str(competition.deadline),
                competition.domain,
                competition.category,
                competition.medals_allowed,
                competition.metric,
                competition.description,
                leaderboard,
            ]
        )
    write_text(root / "solutions.md", "\n".join(table) + "\n")
    write_xlsx(
        root / "kaggle_gold_medal.xlsx", solution_rows, competition_rows
    )
    return len(solution_rows) - 1


def worksheet(rows, widths, link_columns):
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    body = []
    links = []
    relationship_ns = (
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    )
    for number, row in enumerate(rows, 1):
        cells = []
        for index, value in enumerate(row):
            ref = f"{chr(65 + index)}{number}"
            style = 1 if number == 1 else 2
            target = None
            if number > 1 and value:
                if isinstance(link_columns, dict):
                    target = link_columns.get((number, index))
                elif index in link_columns:
                    target = str(value)
            if target:
                identifier = f"rId{len(links) + 1}"
                links.append((ref, identifier, target))
                style = 3
            if isinstance(value, int):
                cells.append(f'<c r="{ref}" s="{style}"><v>{value}</v></c>')
            elif value:
                text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(value))
                cells.append(
                    f'<c r="{ref}" s="{style}" t="inlineStr"><is>'
                    f'<t xml:space="preserve">{escape(text[:32767])}</t>'
                    "</is></c>"
                )
        body.append(f'<row r="{number}">{"".join(cells)}</row>')
    cols = "".join(
        f'<col min="{i}" max="{i}" width="{width}" customWidth="1"/>'
        for i, width in enumerate(widths, 1)
    )
    last = f"{chr(64 + len(widths))}{len(rows)}"
    hyperlinks = "".join(
        f'<hyperlink ref="{ref}" r:id="{identifier}"/>'
        for ref, identifier, _ in links
    )
    sheet = (
        f'<worksheet xmlns="{ns}" xmlns:r="{relationship_ns}">'
        '<sheetViews><sheetView workbookViewId="0" showGridLines="0">'
        '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" '
        'state="frozen"/></sheetView></sheetViews>'
        f"<cols>{cols}</cols><sheetData>{''.join(body)}</sheetData>"
        f'<autoFilter ref="A1:{last}"/>'
        + (f"<hyperlinks>{hyperlinks}</hyperlinks>" if links else "")
        + "</worksheet>"
    )
    relations = "".join(
        f'<Relationship Id="{identifier}" Type="{relationship_ns}/hyperlink" '
        f'Target={quoteattr(target)} TargetMode="External"/>'
        for _, identifier, target in links
    )
    return sheet, relations


def write_xlsx(path, solution_rows, competition_rows):
    sheets = [
        (
            "Решения",
            solution_rows,
            [42, 9, 17, 18, 12, 24, 35, 29, 30, 34, 48, 34, 34],
            {6, 7, 9},
        ),
        (
            "Соревнования",
            competition_rows,
            [42, 14, 17, 18, 15, 25, 62, 36],
            {7},
        ),
    ]
    write_workbook(path, sheets)


def write_workbook(path, sheets):
    """Write an Open XML workbook from sheet names, rows and formatting."""
    from io import BytesIO

    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
    content = "application/vnd.openxmlformats-officedocument.spreadsheetml"
    styles = f'''<styleSheet xmlns="{ns}">
      <fonts count="3">
        <font><sz val="11"/>
          <name val="Calibri"/></font>
        <font><b/><color rgb="FFFFFFFF"/><sz val="11"/>
          <name val="Calibri"/></font>
        <font><u/><color rgb="FF245B93"/><sz val="11"/>
          <name val="Calibri"/></font>
      </fonts>
      <fills count="3">
        <fill><patternFill patternType="none"/></fill>
        <fill><patternFill patternType="gray125"/></fill>
        <fill><patternFill patternType="solid"><fgColor rgb="FF263D52"/>
          <bgColor indexed="64"/></patternFill></fill>
      </fills>
      <borders count="1">
        <border><left/><right/><top/><bottom/><diagonal/></border>
      </borders>
      <cellStyleXfs count="1">
        <xf numFmtId="0" fontId="0" fillId="0" borderId="0"/>
      </cellStyleXfs>
      <cellXfs count="4">
        <xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
        <xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0"
          applyFont="1" applyFill="1" applyAlignment="1">
          <alignment vertical="center" wrapText="1"/></xf>
        <xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"
          applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>
        <xf numFmtId="0" fontId="2" fillId="0" borderId="0" xfId="0"
          applyFont="1" applyAlignment="1">
          <alignment vertical="top" wrapText="1"/></xf>
      </cellXfs>
      <cellStyles count="1">
        <cellStyle name="Normal" xfId="0" builtinId="0"/>
      </cellStyles>
    </styleSheet>'''
    files = BytesIO()
    with ZipFile(files, "w", ZIP_DEFLATED) as archive:
        sheet_names = []
        workbook_relations = []
        overrides = []
        for i, (name, rows, widths, links) in enumerate(sheets, 1):
            sheet, relations = worksheet(rows, widths, links)
            archive.writestr(f"xl/worksheets/sheet{i}.xml", sheet)
            if relations:
                archive.writestr(
                    f"xl/worksheets/_rels/sheet{i}.xml.rels",
                    f'<Relationships xmlns="{pkg}">'
                    f"{relations}</Relationships>",
                )
            sheet_names.append(
                f'<sheet name="{name}" sheetId="{i}" r:id="rId{i}"/>'
            )
            workbook_relations.append(
                f'<Relationship Id="rId{i}" Type="{rel}/worksheet" '
                f'Target="worksheets/sheet{i}.xml"/>'
            )
            overrides.append(
                f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
                f'ContentType="{content}.worksheet+xml"/>'
            )
        archive.writestr(
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            f'<Default Extension="rels" ContentType="{pkg}+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" '
            f'ContentType="{content}.sheet.main+xml"/>'
            '<Override PartName="/xl/styles.xml" '
            f'ContentType="{content}.styles+xml"/>'
            f"{''.join(overrides)}</Types>",
        )
        archive.writestr(
            "_rels/.rels",
            f'<Relationships xmlns="{pkg}"><Relationship Id="rId1" '
            f'Type="{rel}/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships xmlns="{pkg}">{"".join(workbook_relations)}'
            f'<Relationship Id="rId{len(sheets) + 1}" Type="{rel}/styles" '
            'Target="styles.xml"/>'
            "</Relationships>",
        )
        archive.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{ns}" xmlns:r="{rel}">'
            f"<sheets>{''.join(sheet_names)}</sheets></workbook>",
        )
        archive.writestr("xl/styles.xml", styles)
    write_atomic(path, files.getvalue())


def main():
    start = date.fromisoformat(CONFIG["start_date"])
    end = date.fromisoformat(CONFIG["end_date"])
    if start > end:
        raise ValueError("start_date must be no later than end_date")

    (OUTPUT_ROOT / "competitions").mkdir(parents=True, exist_ok=True)
    client = KaggleClient(CACHE_DIR)
    catalog, discovery_failed = discover(client)
    failures = int(discovery_failed)
    candidates = []
    for item in catalog:
        try:
            if (
                item.get("deadline")
                and start <= date.fromisoformat(item["deadline"][:10]) <= end
                and item.get("finalLeaderboardHasBeenVerified") is True
                and item.get("medalsAllowed") is not False
                and item.get("hasLeaderboard") is not False
            ):
                candidates.append(item)
        except (KeyError, ValueError):
            failures += 1

    records = []
    started = time.monotonic()
    progress(0, len(candidates), started, "Final leaderboards")
    with ThreadPoolExecutor(max_workers=CONFIG["workers"]) as executor:
        futures = {
            executor.submit(collect, client, item): item for item in candidates
        }
        for done, future in enumerate(as_completed(futures), 1):
            slug = futures[future]["competitionName"]
            try:
                competition, solutions, errors = future.result()
                records.append((competition, solutions))
                failures += len(errors)
            except (OSError, RuntimeError, KeyError, ValueError):
                failures += 1
            progress(done, len(candidates), started, slug)

    records.sort(
        key=lambda result: (result[0].deadline, result[0].slug), reverse=True
    )
    if any(solutions for _, solutions in records) or not failures:
        total = export(OUTPUT_ROOT, records, start, end, local_archive=False)
        print(f"Exported {total} write-ups to {OUTPUT_ROOT}")
    else:
        print("No data available to export. Kept any previous catalog.")
    failed_requests = client.requests - client.successful_requests
    print(
        f"Successful API requests: {client.successful_requests} | "
        f"Failed API requests: {failed_requests} | "
        f"Cache hits: {client.cache_hits}"
    )
    print(f"Collection errors after retries: {failures}")
    print("Rerun to improve coverage. Successful responses are cached.")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
