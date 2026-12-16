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
                "description": "背景（自然な日本語で記載）",
            },
            "population": {
                "type": "STRING",
                "description": "対象（自然な日本語で記載）",
            },
            "methods": {
                "type": "STRING",
                "description": "方法（自然な日本語で記載）",
            },
            "statistical_methods": {
                "type": "STRING",
                "description": "統計手法（自然な日本語で記載）",
            },
            "primary_outcome_results": {
                "type": "STRING",
                "description": "主要評価の結果（自然な日本語で記載）",
            },
            "secondary_outcome_results": {
                "type": "STRING",
                "description": "副次評価の結果（自然な日本語で記載）",
            },
            "discussion": {
                "type": "STRING",
                "description": "考察（自然な日本語で記載）",
            },
            "limitations": {
                "type": "STRING",
                "description": "限界（自然な日本語で記載）",
            },
        },
        "required": [
            "title_ja",
            "notability_score",
            "notability_reason",
            "background",
            "population",
            "methods",
            "statistical_methods",
            "primary_outcome_results",
            "secondary_outcome_results",
            "discussion",
            "limitations",
        ],
    }


def _truncate_full_text(text: str, max_chars: int = 45000) -> str:
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.7)
    tail = max_chars - head
    return text[:head] + "\n\n...[中略]...\n\n" + text[-tail:]


def summarize_full_paper(
    client: genai.Client,
    paper: FullTextPaper,
    domain: DomainConfig,
    model: str = "gemini-3.5-flash-lite",
) -> dict:
    body_text = _truncate_full_text(paper.full_text)
    schema = build_summary_schema(domain.label)
    prompt = f"""
以下のオープンアクセス論文の本文または抄録・記事情報を読み、{domain.focus_prompt}に関する臨床実践・有効性・安全性・用法用量の情報を抽出し、指定された8項目と注目度（0〜10点）および日本語訳タイトルを出力してください。

【出力ルール】
1. 論文が英語やその他の言語で書かれていても、出力するすべての項目（title_ja、notability_reason、background、population、methods、statistical_methods、primary_outcome_results、secondary_outcome_results、discussion、limitations）は必ず自然な日本語で記載してください。
2. 専門用語・薬剤名・用量・評価指標・統計値（HR、OR、RR、95%CI、p値、スコア名など）は、日本語文の中で分かりやすく正確な形でそのまま保持してください。
3. 本文・抄録に記載がない項目は推測せず「記載なし」と明記してください。

Source: {paper.source}
Title: {paper.title}
Journal: {paper.journal}
Published: {paper.published}
URL: {paper.url}

=== Abstract ===
{paper.abstract}

=== Full Text / Article Content ===
{body_text}
""".strip()

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.1,
        ),
    )
    parsed = json.loads(response.text)
    parsed["title"] = paper.title
    parsed["journal"] = paper.journal
    parsed["url"] = paper.url
    parsed["published"] = paper.published
    parsed["source"] = paper.source
    return parsed


def build_obsidian_markdown(date_str: str, domain: DomainConfig, ranked_summaries: list[dict]) -> str:
    lines = [
        "---",
        f"date: {date_str}",
        "tags:",
        "  - 最新論文要約",
        f"  - {domain.tag}",
        "  - open-access",
        "---",
        "",
        f"# {date_str} {domain.label} 注目論文要約",
        "",
    ]
    if not ranked_summaries:
        lines.append("本日の新規オープンアクセス注目論文はありませんでした。")
        return "\n".join(lines)

    for idx, item in enumerate(ranked_summaries, start=1):
        title_ja = (item.get("title_ja") or "").strip()
        display_title = f"{title_ja}（{item['title']}）" if title_ja else item["title"]
        lines.extend([
            f"## {idx}. {display_title}（注目度: {item['notability_score']}/10）",
            "",
            f"- **掲載誌**: {item['journal']} | **公開**: {item['published'] or '不明'} | **ソース**: {item.get('source', '')}",
            f"- **本文URL**: {item['url']}",
            f"- **注目理由**: {item['notability_reason']}",
            "",
            f"### 背景\n{item['background']}",
            f"### 対象\n{item['population']}",
            f"### 方法\n{item['methods']}",
            f"### 統計手法\n{item['statistical_methods']}",
            f"### 主要評価の結果\n{item['primary_outcome_results']}",
            f"### 副次評価の結果\n{item['secondary_outcome_results']}",
            f"### 考察\n{item['discussion']}",
            f"### 限界\n{item['limitations']}",
            "",
            "---",
            "",
        ])
    return "\n".join(lines)


DOMAINS: list[DomainConfig] = [
    DomainConfig(
        key="cardiology",
        label="循環器薬",
        tag="循環器薬",
        file_suffix="循環器注目論文要約.md",
        focus_prompt="循環器薬（心不全・不整脈・冠動脈疾患・腫瘍循環器などの治療薬）",
        query=(
            '("heart failure" OR "atrial fibrillation" OR "coronary" OR "cardiovascular" OR "cardio-oncology") '
            'AND ("drug" OR "medication" OR "pharmacotherapy" OR "therapy" OR "treatment" OR "anticoagulant" OR "antiplatelet")'
        ),
        ja_query="心不全 薬物療法",
    ),
    DomainConfig(
        key="epilepsy",
        label="てんかん薬",
        tag="てんかん薬",
        file_suffix="てんかん注目論文要約.md",
        focus_prompt="てんかん薬（抗てんかん発作薬・てんかん重積状態などの薬物療法）",
        query=(
            '("epilepsy" OR "seizure" OR "status epilepticus") '
            'AND ("drug" OR "medication" OR "antiseizure" OR "antiepileptic" OR "pharmacotherapy" OR "therapy" OR "treatment")'
        ),
        ja_query="てんかん 薬物療法",
    ),
    DomainConfig(
        key="pharmacy",
        label="薬剤師",
        tag="薬剤師",
        file_suffix="薬剤師注目論文要約.md",
        focus_prompt="薬剤師の臨床業務・薬物療法管理・服薬指導・チーム医療・抗菌薬適正使用・ポリファーマシー対策などの実践とエビデンス",
        query=(
            '("pharmacist" OR "pharmacists" OR "clinical pharmacy" OR "pharmaceutical care" '
            'OR "medication therapy management" OR "medication reconciliation" OR "deprescribing" '
            'OR "antimicrobial stewardship") '
            'AND ("hospital" OR "outpatient" OR "patient" OR "outcomes" OR "intervention" OR "safety")'
        ),
        ja_query="薬剤師 薬物療法",
    ),
]


def run_domain(client: genai.Client, store: SeenStore, out_dir: Path, date_str: str, domain: DomainConfig) -> None:
    pubmed_papers = fetch_open_pubmed_pmc(domain.query, retmax=30)
    jstage_papers = fetch_jstage_articles(domain.ja_query, retmax=10, pubyear_from=2025)
    candidates = pubmed_papers + jstage_papers
    new_papers = store.filter_new(candidates)

    # 1回の実行でAPI負荷が高くなりすぎないよう未読上位10件を要約対象にする
    target_papers = new_papers[:10]

    summaries: list[dict] = []
    summarized_papers: list[FullTextPaper] = []
    for paper in target_papers:
        try:
            summaries.append(summarize_full_paper(client, paper, domain=domain))
            summarized_papers.append(paper)
            time.sleep(1.0)
        except Exception as exc:
            print(f"[WARN] 要約失敗 ({domain.key} / {paper.uid}): {exc}")

    high_notability = [s for s in summaries if s.get("notability_score", 0) >= 6]
    selected = high_notability if high_notability else summaries
    selected.sort(key=lambda x: x.get("notability_score", 0), reverse=True)
    top_papers = selected[:5]

    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{date_str}_{domain.file_suffix}"
    md_path.write_text(build_obsidian_markdown(date_str, domain, top_papers), encoding="utf-8")

    # 要約に成功した論文のみ既読として記録する
    store.mark_seen(summarized_papers)
    print(
        f"[{domain.label}] 保存完了: {md_path} "
        f"（PMC {len(pubmed_papers)}件 + J-STAGE {len(jstage_papers)}件 / 新着 {len(new_papers)}件 / 要約成功 {len(summarized_papers)}件 / 掲載 {len(top_papers)}件）"
    )


def main() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("環境変数 GEMINI_API_KEY が設定されていません。")

    jst = ZoneInfo("Asia/Tokyo")
    date_str = datetime.now(jst).strftime("%Y-%m-%d")

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "最新論文要約"
    state_path = repo_root / "state" / "seen_papers.json"

    store = SeenStore(state_path)
    client = genai.Client()

    for domain in DOMAINS:
        run_domain(client, store, out_dir, date_str, domain)


if __name__ == "__main__":
    main()
