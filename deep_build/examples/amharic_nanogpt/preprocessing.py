import json
import emoji
import unicodedata
import re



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


def filter_amharic(text):

    # Temporarily protect the special token
    text = text.replace("<end>", "ልዩቶክን")

    result = []

    for char in text:

        cp = ord(char)

        # Ethiopic block
        if 0x1200 <= cp <= 0x137F:
            result.append(char)

        # Arabic numerals 0-9
        elif "0" <= char <= "9":
            result.append(char)

        # Whitespace
        elif char.isspace():
            result.append(char)

        # Common punctuation
        elif char in ".,!?;:'\"()-[]{}።፣፤፥፦፧፨":
            result.append(char)

    # Restore special token
    text = "".join(result)
    text = text.replace("ልዩቶክን", "<end>")


    return text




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
    print("url and telegram links removed")

    # 2. Remove Telegram usernames (@username)
    content = re.sub(
        r"(?<!\w)@[\w]+",
        "",
        content
    )
    print("telegram usernames removed")

    # 3. Remove hashtags (#hashtag)
    content = re.sub(
        r"(?<!\w)#[\w]+",
        "",
        content
    )

    print("hashtages removed")
    #remove emojies
    content = emoji.replace_emoji(content, replace="")
    print("any emojies removed")

    #filter rarely used strange charachters

    content = filter_amharic(content)
    print("amharic content filtered")
    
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

def split_dataset(dataset_file, split_pos=0.8):
    with open(dataset_file, "r", encoding="utf-8") as f:
        content = f.read()

    train_len = int(len(content) * split_pos)
    with open("dataset/training_set.txt", "w", encoding="utf-8") as f:
        f.write(content[:train_len])

    with open("dataset/validation_set.txt", "w", encoding="utf-8") as f:
        f.write(content[train_len:])






