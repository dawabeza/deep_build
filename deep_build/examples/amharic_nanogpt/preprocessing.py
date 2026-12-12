import json


def extract_text(input_file, output_file):
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    messages = data.get("messages", [])

    with open(output_file, "a", encoding="utf-8") as out:
        for message in messages:
            text = message.get("text", "")

            if isinstance(text, list):
                text = "".join(
                    item if isinstance(item, str)
                    else item.get("text", "")
                    for item in text
                )

            if isinstance(text, str) and text.strip():
                out.write(text.strip() + "\n<end>\n")

    print(f"Extracted {len(messages)} messages.")




import re

def clean_corpus(input_file, output_file):

    with open(input_file, "r", encoding="utf-8") as f:
        content = f.read()

    original_chars = len(content)

    # 1. Remove URLs, including Telegram links
    content = re.sub(
        r"""(?i)(?:https?://|www\.)[^\s<>]+|(?:t\.me|telegram\.me)/[^\s<>]+""",
        "",
        content
    )

    # 2. Remove Telegram usernames (@username)
    content = re.sub(
        r"(?<!\w)@[\w]+",
        "",
        content
    )

    # 3. Remove hashtags (#hashtag)
    content = re.sub(
        r"(?<!\w)#[\w]+",
        "",
        content
    )

    # 4. Preserve message boundaries
    messages = content.split("<end>")
    cleaned_messages = []

    for message in messages:
        message = re.sub(r"[ \t]+", " ", message)
        message = message.strip()

        if message:
            cleaned_messages.append(message)

    # 5. Reconstruct corpus
    cleaned_content = "\n<end>\n".join(cleaned_messages)

    with open(output_file, "w", encoding="utf-8") as f:
        if cleaned_content:
            f.write(cleaned_content + "\n<end>\n")

    print(f"Original characters: {original_chars:,}")
    print(f"Cleaned characters: {len(cleaned_content):,}")
    print(f"Messages retained: {len(cleaned_messages):,}")
    print(f"Output: {output_file}")
