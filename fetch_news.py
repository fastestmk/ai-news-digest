#!/usr/bin/env python3
"""
AI News Digest - Fetches top AI news via RSS, ranks with Claude, emails summary.
"""

import os
import sys
import smtplib
import logging
from datetime import datetime, timezone, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import feedparser
import anthropic
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(os.path.dirname(__file__), "news.log")),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

RSS_FEEDS = [
    # General AI
    ("VentureBeat AI",       "https://venturebeat.com/category/ai/feed/"),
    ("TechCrunch AI",        "https://techcrunch.com/category/artificial-intelligence/feed/"),
    ("The Verge AI",         "https://www.theverge.com/ai-artificial-intelligence/rss/index.xml"),
    ("Ars Technica",         "https://feeds.arstechnica.com/arstechnica/index"),
    ("Wired AI",             "https://www.wired.com/feed/tag/ai/latest/rss"),
    ("MIT Tech Review",      "https://www.technologyreview.com/feed/"),
    ("HackerNews AI",        "https://hnrss.org/newest?q=artificial+intelligence&points=50"),
    ("DeepMind Blog",        "https://deepmind.google/blog/rss.xml"),
    ("OpenAI Blog",          "https://openai.com/blog/rss.xml"),
    ("Google AI Blog",       "https://blog.google/technology/ai/rss/"),
    ("Import AI",            "https://importai.substack.com/feed"),
    ("AI Business",          "https://aibusiness.com/rss.xml"),
    # LLM
    ("HN LLM",               "https://hnrss.org/newest?q=LLM+OR+language+model+OR+GPT+OR+Gemini+OR+Claude&points=30"),
    ("HN Fine-tuning",       "https://hnrss.org/newest?q=fine+tuning+OR+RAG+OR+transformer&points=30"),
    ("VentureBeat LLM",      "https://venturebeat.com/category/ai/feed/"),
    ("The Decoder",          "https://the-decoder.com/feed/"),
    # AI Video
    ("HN AI Video",          "https://hnrss.org/newest?q=AI+video+generation+OR+Sora+OR+Runway+OR+Kling+OR+Pika+OR+Veo&points=20"),
    ("TechCrunch Video",     "https://techcrunch.com/tag/video-generation/feed/"),
    ("The Verge Video",      "https://www.theverge.com/video/rss/index.xml"),
    ("VentureBeat Video",    "https://venturebeat.com/tag/video-generation/feed/"),
    # Robotics
    ("IEEE Spectrum Robotics",   "https://spectrum.ieee.org/feeds/topic/robotics.rss"),
    ("TechCrunch Robotics",      "https://techcrunch.com/category/robotics/feed/"),
    ("Reddit r/robotics",        "https://www.reddit.com/r/robotics/top.rss?t=day"),
    # Reddit
    ("Reddit r/artificial",      "https://www.reddit.com/r/artificial/top.rss?t=day"),
    ("Reddit r/MachineLearning", "https://www.reddit.com/r/MachineLearning/top.rss?t=day"),
    ("Reddit r/LocalLLaMA",      "https://www.reddit.com/r/LocalLLaMA/top.rss?t=day"),
    ("Reddit r/singularity",     "https://www.reddit.com/r/singularity/top.rss?t=day"),
]

MAX_ARTICLES_PER_FEED = 8
LOOKBACK_HOURS = 24


def fetch_articles() -> list[dict]:
    cutoff = datetime.now(timezone.utc) - timedelta(hours=LOOKBACK_HOURS)
    articles = []

    reddit_agent = "Mozilla/5.0 (compatible; AINewsBot/1.0)"

    for source, url in RSS_FEEDS:
        try:
            if "reddit.com" in url:
                feed = feedparser.parse(url, agent=reddit_agent)
            else:
                feed = feedparser.parse(url)
            count = 0
            for entry in feed.entries:
                if count >= MAX_ARTICLES_PER_FEED:
                    break
                # Parse publish date
                pub = None
                if hasattr(entry, "published_parsed") and entry.published_parsed:
                    pub = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
                elif hasattr(entry, "updated_parsed") and entry.updated_parsed:
                    pub = datetime(*entry.updated_parsed[:6], tzinfo=timezone.utc)

                # Skip if no date or older than LOOKBACK_HOURS
                if not pub or pub < cutoff:
                    continue

                summary = getattr(entry, "summary", "") or ""
                # Strip HTML tags roughly
                import re
                summary = re.sub(r"<[^>]+>", "", summary)[:500]

                articles.append({
                    "source": source,
                    "title": entry.get("title", "No title"),
                    "url": entry.get("link", ""),
                    "published": pub.strftime("%Y-%m-%d %H:%M UTC") if pub else "Unknown",
                    "summary": summary.strip(),
                })
                count += 1

            log.info(f"  {source}: {count} articles fetched")
        except Exception as e:
            log.warning(f"  {source}: failed ({e})")

    return articles


def rank_with_claude(articles: list[dict]) -> str:
    if not articles:
        return "No articles found."

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY not set in .env")

    client = anthropic.Anthropic(api_key=api_key)

    articles_text = "\n\n".join(
        f"[{i+1}] SOURCE: {a['source']}\n"
        f"TITLE: {a['title']}\n"
        f"DATE: {a['published']}\n"
        f"URL: {a['url']}\n"
        f"SUMMARY: {a['summary']}"
        for i, a in enumerate(articles)
    )

    prompt = f"""You are an AI news editor. Below are {len(articles)} recent AI articles (all from the last 24 hours) collected from top tech publications.

Your task:
1. Select exactly 20 stories total with this mandatory breakdown:
   - 6 stories (30%) about AI VIDEO: video generation models, tools like Sora/Runway/Kling/Pika/Veo, AI film/animation, video editing AI. Label each with 🎬.
   - 4 stories (20%) about LLMs: large language models, new model releases, fine-tuning, RAG, benchmarks, GPT/Gemini/Claude/Llama updates. Label each with 🧠.
   - 2 stories (10%) sourced from Reddit (sources starting with "Reddit r/artificial", "Reddit r/MachineLearning", "Reddit r/LocalLLaMA", "Reddit r/singularity"): pick the most upvoted/discussed community posts. Label each with 🔴.
   - 1 story (5%) about AI Robotics: robot models, humanoid robots, robotic arms, autonomous systems, Boston Dynamics, Figure, Tesla Optimus, etc. Label with 🤖.
   - 7 stories (35%) about general AI: AI policy, research breakthroughs, AI in industry, multimodal AI, etc. Label each with ⚡.
   If a category has fewer strong stories than required, pick the best available ones from that category anyway.
2. Within each category, rank by importance (most important first).
3. Present them grouped by category in this order: 🎬 AI Video → 🧠 LLM → 🔴 Reddit → 🤖 Robotics → ⚡ General AI.
4. For each story, write a 2-3 sentence digest explaining why it matters.

Return ONLY a clean HTML email body (no <html>/<body> wrapper needed) with this structure:
- A bold category section header (e.g. <h2>🎬 AI Video</h2>, <h2>🤖 Robotics</h2>)
- For each story: a numbered heading with the article title as a link, a "Why it matters" paragraph, source and date on one line.

Today's date: {datetime.now().strftime("%B %d, %Y")}

ARTICLES:
{articles_text}"""

    log.info("Asking Claude to rank and summarize...")
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


def send_email(html_body: str):
    smtp_host = os.environ.get("SMTP_HOST", "smtp.gmail.com")
    smtp_port = int(os.environ.get("SMTP_PORT", "587"))
    smtp_user = os.environ.get("SMTP_USER")
    smtp_pass = os.environ.get("SMTP_PASS")
    to_email  = os.environ.get("TO_EMAIL", "fastestmk330@gmail.com")

    if not smtp_user or not smtp_pass:
        raise ValueError("SMTP_USER and SMTP_PASS must be set in .env")

    subject = f"AI News Digest — {datetime.now().strftime('%B %d, %Y')}"

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"]    = smtp_user
    msg["To"]      = to_email

    plain = "Please view this email in an HTML-capable client."
    msg.attach(MIMEText(plain, "plain"))

    full_html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  body {{ font-family: Arial, sans-serif; max-width: 700px; margin: auto; color: #222; }}
  h1   {{ color: #1a1a2e; border-bottom: 2px solid #e94560; padding-bottom: 8px; }}
  h2   {{ font-size: 1em; color: #16213e; margin-bottom: 4px; }}
  a    {{ color: #e94560; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  .meta {{ font-size: 0.8em; color: #888; margin-top: 4px; }}
  .story {{ margin-bottom: 24px; padding-bottom: 16px; border-bottom: 1px solid #eee; }}
  .footer {{ font-size: 0.75em; color: #aaa; margin-top: 32px; }}
</style>
</head><body>
<h1>AI News Digest &mdash; {datetime.now().strftime('%B %d, %Y')}</h1>
{html_body}
<p class="footer">Generated by AI News Bot &bull; Sources: VentureBeat, TechCrunch, The Verge, Ars Technica, Wired, MIT Tech Review, HackerNews, DeepMind, OpenAI</p>
</body></html>"""

    msg.attach(MIMEText(full_html, "html"))

    with smtplib.SMTP(smtp_host, smtp_port) as server:
        server.starttls()
        server.login(smtp_user, smtp_pass)
        server.sendmail(smtp_user, to_email, msg.as_string())

    log.info(f"Email sent to {to_email}")


def main():
    log.info("=== AI News Digest starting ===")

    log.info("Fetching articles from RSS feeds...")
    articles = fetch_articles()
    log.info(f"Total articles collected: {len(articles)}")

    if not articles:
        log.warning("No articles fetched. Exiting.")
        sys.exit(1)

    html_body = rank_with_claude(articles)

    log.info("Sending email...")
    send_email(html_body)

    log.info("=== Done ===")


if __name__ == "__main__":
    main()
