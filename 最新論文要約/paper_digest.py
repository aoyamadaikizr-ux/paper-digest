from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from google import genai
from google.genai import types


@dataclass
class FullTextPaper:
    source: str
    uid: str
    title: str
    journal: str
    url: str
    published: str
    abstract: str
    full_text: str


@dataclass(frozen=True)
class DomainConfig:
    key: str
    label: str
    tag: str
    query: str
    ja_query: str
    file_suffix: str
    focus_prompt: str


def _fetch_text(url: str, timeout: int = 25) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "CardioEpilepsyDrugDigest/1.0 (mailto:researcher@example.com)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _extract_pmc_full_text(pmcid: str, email: str) -> str:
    numeric_id = pmcid.replace("PMC", "").strip()
    if not numeric_id:
        return ""

    params = {
        "db": "pmc",
        "id": numeric_id,
        "retmode": "xml",
        "tool": "cardio_epilepsy_drug_digest",
        "email": email,
    }
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?{urllib.parse.urlencode(params)}"
    root = ET.fromstring(_fetch_text(url, timeout=30))
    body = root.find(".//body")
    if body is None:
        return ""

    sections: list[str] = []
    for sec in body.findall("./sec"):
        sec_title_el = sec.find("./title")
        sec_title = _clean_ws("".join(sec_title_el.itertext())) if sec_title_el is not None else "Section"
        paras = [_clean_ws("".join(p.itertext())) for p in sec.findall(".//p")]
        paras = [p for p in paras if p]
        if paras:
            sections.append(f"### {sec_title}\n" + "\n".join(paras))

    if sections:
        return "\n\n".join(sections)

    paras = [_clean_ws("".join(p.itertext())) for p in body.findall(".//p")]
    return "\n".join([p for p in paras if p])


def fetch_open_pubmed_pmc(
    query: str,
    retmax: int = 30,
    email: str = "researcher@example.com",
) -> list[FullTextPaper]:
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    open_query = f"({query}) AND (free full text[filter]) AND (pubmed pmc[sb])"
    search_params = {
        "db": "pubmed",
        "term": open_query,
        "retmax": str(retmax),
        "sort": "pub_date",
        "retmode": "json",
        "tool": "cardio_epilepsy_drug_digest",
        "email": email,
    }
    search_data = json.loads(_fetch_text(f"{base}/esearch.fcgi?{urllib.parse.urlencode(search_params)}"))
    pmids = search_data.get("esearchresult", {}).get("idlist", [])
    if not pmids:
        return []

    time.sleep(0.4)
    fetch_params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
        "tool": "cardio_epilepsy_drug_digest",
        "email": email,
    }
    root = ET.fromstring(_fetch_text(f"{base}/efetch.fcgi?{urllib.parse.urlencode(fetch_params)}"))

    papers: list[FullTextPaper] = []
    for article in root.findall(".//PubmedArticle"):
        pmcid = ""
        for aid in article.findall(".//PubmedData/ArticleIdList/ArticleId"):
            if aid.attrib.get("IdType") == "pmc":
                pmcid = _clean_ws(aid.text or "")
                break
        if not pmcid:
            continue

        title_el = article.find(".//ArticleTitle")
        title = _clean_ws("".join(title_el.itertext())) if title_el is not None else ""
        journal = _clean_ws(article.findtext(".//Journal/Title") or "")
        pub_year = _clean_ws(article.findtext(".//Journal/JournalIssue/PubDate/Year") or "")
        abs_parts = [_clean_ws("".join(el.itertext())) for el in article.findall(".//Abstract/AbstractText")]
        abstract = "\n".join([p for p in abs_parts if p])

        time.sleep(0.4)
        try:
            full_text = _extract_pmc_full_text(pmcid, email=email)
        except Exception as exc:
            print(f"[WARN] PMC本文取得失敗 ({pmcid}): {exc}")
            full_text = ""

        if len(full_text) >= 1500:
            papers.append(
                FullTextPaper(
                    source="pubmed_pmc",
                    uid=f"pmc:{pmcid}",
                    title=title,
                    journal=journal,
                    url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
                    published=pub_year,
                    abstract=abstract,
                    full_text=full_text,
                )
            )
    return papers


def _local_name(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _find_text_by_local(elem: ET.Element, target_names: list[str]) -> str:
    for name in target_names:
        for child in elem.iter():
            if _local_name(child.tag) == name:
                txt = _clean_ws("".join(child.itertext()))
                if txt:
                    return txt
    return ""


def fetch_jstage_articles(
    ja_query: str,
    retmax: int = 10,
    pubyear_from: int | None = None,
) -> list[FullTextPaper]:
    if not ja_query.strip():
        return []

    params: dict[str, str] = {
        "service": "3",
        "text": ja_query,
        "count": str(retmax),
    }
    if pubyear_from is not None:
        params["pubyearfrom"] = str(pubyear_from)

    url = f"https://api.jstage.jst.go.jp/searchapi/do?{urllib.parse.urlencode(params)}"
    try:
        xml_text = _fetch_text(url, timeout=25)
        root = ET.fromstring(xml_text)
    except Exception as exc:
        print(f"[WARN] J-STAGE取得失敗 ({ja_query}): {exc}")
        return []

    entries = [el for el in root.iter() if _local_name(el.tag) in ("entry", "item")]
    papers: list[FullTextPaper] = []

    for item in entries:
        title = _find_text_by_local(item, ["article_title", "title"])
        journal = _find_text_by_local(item, ["material_title", "journal_title", "source"])
        pub_year = _find_text_by_local(item, ["pubyear", "published", "updated", "year"])
        abstract = _find_text_by_local(item, ["abstract", "summary", "description"])

        link = ""
        for child in item.iter():
            if _local_name(child.tag) in ("article_link", "link", "url", "id"):
                href = child.attrib.get("href", "").strip()
                txt = _clean_ws("".join(child.itertext()))
                candidate = href or txt
                if candidate.startswith("http"):
                    link = candidate
                    break

        uid_raw = link or f"{journal}:{title}:{pub_year}"
        if not title or not uid_raw:
            continue

        body_text = abstract if len(abstract) >= 80 else f"{title}\n{abstract}".strip()
        papers.append(
            FullTextPaper(
                source="jstage",
                uid=f"jstage:{uid_raw}",
                title=title,
                journal=journal,
                url=link or "https://www.jstage.jst.go.jp/",
                published=pub_year,
                abstract=abstract,
                full_text=body_text,
            )
        )
    return papers


class SeenStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.seen: set[str] = set()
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.seen = set(data.get("seen_uids", []))

    def filter_new(self, papers: list[FullTextPaper]) -> list[FullTextPaper]:
        return [p for p in papers if p.uid and p.uid not in self.seen]

    def mark_seen(self, papers: list[FullTextPaper]) -> None:
        if not papers:
            return
        for p in papers:
            if p.uid:
                self.seen.add(p.uid)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps({"seen_uids": sorted(self.seen)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def build_summary_schema(domain_label: str) -> dict:
    return {
        "type": "OBJECT",
        "properties": {
            "title_ja": {
                "type": "STRING",
                "description": "論文タイトルの自然な日本語訳（専門用語や薬剤名・略語は適切に保持）",
            },
            "notability_score": {
                "type": "INTEGER",
                "description": f"{domain_label}の臨床・薬物療法における注目度スコア（0〜10の整数）",
            },
            "notability_reason": {
                "type": "STRING",
                "description": "注目度の選定理由（自然な日本語で明快に記載）",
            },
            "background": {
                "type": "STRING",
                "description": "背景（自然な日本語で
