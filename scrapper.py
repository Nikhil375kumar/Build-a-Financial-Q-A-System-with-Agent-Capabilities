import requests
from bs4 import BeautifulSoup
import os
import json
import re

def fetch_html(url: str) -> str:
    headers = {
        "User-Agent": "UniqusAI-Assignment/1.0 (nikhil375kumar@gmail.com)"  # SEC requires email
    }
    resp = requests.get(url, headers=headers)
    resp.raise_for_status()
    return resp.text

def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def extract_all_text(html: str):
    soup = BeautifulSoup(html, "lxml")

    # remove junk tags
    for tag in soup(["script", "style", "header", "footer", "nav"]):
        tag.decompose()

    seen = set()
    content = []
    for tag in soup.find_all(["p", "div", "span", "td", "th", "h1", "h2", "h3"]):
        txt = clean_text(tag.get_text(" ", strip=True))

        # Filtering rules
        if not txt:
            continue
        if len(txt) < 20:  # skip very short lines
            continue
        if txt.startswith("_____"):  # remove separators
            continue
        if re.match(r"^[^a-zA-Z]+$", txt):  # skip text with no letters
            continue
        if "us-gaap:" in txt or "xbrli:" in txt or "iso4217:" in txt:
            continue

        # Deduplicate
        if txt in seen:
            continue
        seen.add(txt)

        content.append(txt)

    return content

def save_dataset(company: str, year: str, content, out_folder="dataset"):
    os.makedirs(out_folder, exist_ok=True)
    data = {
        "company": company,
        "year": year,
        "chunks": [{"id": i, "text": txt} for i, txt in enumerate(content, 1)]
    }
    fname = f"{company}_{year}.json"
    path = os.path.join(out_folder, fname)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"✅ Saved dataset to {path} with {len(content)} chunks")

def main():
    # URLs and company-year mappings
    urls = [
        ("GOOGL", "2022", "https://www.sec.gov/Archives/edgar/data/1652044/000165204423000016/goog-20221231.htm"),
        ("GOOGL", "2023", "https://www.sec.gov/Archives/edgar/data/1652044/000165204424000022/goog-20231231.htm"),
        ("GOOGL", "2024", "https://www.sec.gov/Archives/edgar/data/1652044/000165204425000014/goog-20241231.htm"),
        ("MSFT", "2022", "https://www.sec.gov/Archives/edgar/data/789019/000156459022026876/msft-10k_20220630.htm"),
        ("MSFT", "2023", "https://www.sec.gov/Archives/edgar/data/789019/000095017023035122/msft-20230630.htm"),
        ("MSFT", "2024", "https://www.sec.gov/Archives/edgar/data/789019/000095017024087843/msft-20240630.htm"),
        ("NVDA", "2022", "https://www.sec.gov/Archives/edgar/data/1045810/000104581022000036/nvda-20220130.htm"),
        ("NVDA", "2023", "https://www.sec.gov/Archives/edgar/data/1045810/000104581023000017/nvda-20230129.htm"),
        ("NVDA", "2024", "https://www.sec.gov/Archives/edgar/data/1045810/000104581024000029/nvda-20240128.htm"),
    ]

    # Loop through each company and year and fetch data
    for company, year, url in urls:
        print(f"🔍 Fetching {company} {year} 10-K filing...")
        html = fetch_html(url)
        content = extract_all_text(html)

        print(f"📄 Extracted {len(content)} text blocks for {company} {year}")
        for t in content[:5]:  # Preview first 5 chunks
            print("-", t[:200], "...")  # Show only first 200 characters for preview

        save_dataset(company, year, content)

if __name__ == "__main__":
    main()
