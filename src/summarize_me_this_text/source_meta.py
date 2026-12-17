"""Detect YouTube URL / Video ID in transcript-style source intros."""

from __future__ import annotations

import re
from dataclasses import dataclass

_URL_LINE = re.compile(
    r"(?im)^(?:\*\*)?URL(?:\*\*)?\s*:\s*(https?://\S+)"
)
_VIDEO_ID_LINE = re.compile(
    r"(?im)^(?:\*\*)?Video\s*ID(?:\*\*)?\s*:\s*([A-Za-z0-9_-]{6,})"
)
_YOUTUBE_URL = re.compile(
    r"(https?://(?:www\.)?(?:youtube\.com/watch\?[\w&=.-]*v=|youtu\.be/)([A-Za-z0-9_-]{6,})[^\s]*)",
    re.IGNORECASE,
)
_TITLE_LINE = re.compile(r"(?m)^#\s+(.+?)\s*$")


@dataclass(frozen=True)
class YoutubeSourceMeta:
    url: str | None = None
    video_id: str | None = None
    title: str | None = None

    @property
    def present(self) -> bool:
        return bool(self.url)

    def header_lines(self, *, display_title: str) -> str:
        """Markdown lines to insert under the H1 (rezmyt-style), or empty."""
        if not self.url:
            return ""
        title = (self.title or display_title).strip() or display_title
        lines = [
            f"**Video:** [{title}]({self.url})",
            f"**URL:** {self.url}",
        ]
        if self.video_id:
            lines.append(f"**Video ID:** {self.video_id}")
        return "\n".join(lines) + "\n"


def _preamble(text: str, *, max_chars: int = 2500) -> str:
    """Intro before the first --- separator (transcript metadata block)."""
    head = text[:max_chars]
    if "\n---\n" in head:
        return head.split("\n---\n", 1)[0]
    if "\n---\r\n" in head:
        return head.split("\n---\r\n", 1)[0]
    return "\n".join(head.splitlines()[:40])


def extract_youtube_meta(text: str) -> YoutubeSourceMeta:
    """
    Read URL / Video ID / title from a youtube-clean-transcript style intro.

    Example::

        # Some Title
        URL: https://youtu.be/AyjA4JRhgoA?si=...
        Video ID: AyjA4JRhgoA

        ---
    """
    pre = _preamble(text)
    url: str | None = None
    video_id: str | None = None
    title: str | None = None

    m = _URL_LINE.search(pre)
    if m:
        url = m.group(1).rstrip(").,]>")

    m = _VIDEO_ID_LINE.search(pre)
    if m:
        video_id = m.group(1)

    m = _TITLE_LINE.search(pre)
    if m:
        title = m.group(1).strip()

    if not url:
        m = _YOUTUBE_URL.search(pre)
        if m:
            url = m.group(1).rstrip(").,]>")
            if not video_id:
                video_id = m.group(2)

    if url and not video_id:
        m = _YOUTUBE_URL.search(url)
        if m:
            video_id = m.group(2)

    if not url and not video_id:
        return YoutubeSourceMeta()
    return YoutubeSourceMeta(url=url, video_id=video_id, title=title)
