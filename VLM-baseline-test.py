"""
VLM baseline testing for grocery detection

Objective : get an accuracy rating of VLM model from Anthropic Platform to compare with the trained model

Process : create an Anthropic API key 
          send an image to Claude with prompt for JSON return format
"""

import sys
import json
import base64
import mimetypes
from pathlib import Path

from dotenv import load_dotenv
import anthropic

load_dotenv()

PROMPT = """You are looking at a photo of a pantry, fridge, or countertop.

Identiy every distinct food ingredient visible in the image and leave out other non-food, non-edible items.

For each food item detected, report: 
- "item" : the specific ingredient name (e.g. "apple", "cheddar cheese", "milk", "cabbage", "eggs")
- "quantity_type" : either "count" for countable items or "presence" for items that you can't count in units like "milk", "cheese")
- "quantity" : for "quantity_type" == "count" give the quantity and for "presence" give "full", "partial", "low" or "empty" if possible
- "confidence" : your confidence in this identification between 0.0 to 1.0,
    If unsure of an item, still include with a lower confidence level

Return ONLY JSON array of objects in this format. No other texst, no markdown code fences, no explanation. 
"""

def encode_image(path : str) -> tuple[str,str]:
    """ 
    (path : str) --> tells the argument to be passed is a string
    -> tuple[str,str] --> returned value is a tuple with strings

    """

    media_type, _ = mimetypes.guess_type(path)
    """
        import mimetypes

        mimetypes.guess_type returns (filetype, compressing algorithm)
        # Standard file
        print(mimetypes.guess_type("index.html"))    
        # Returns: ('text/html', None)

        # Compressed file
        print(mimetypes.guess_type("archive.tar.gz")) 
        # Returns: ('application/x-tar', 'gzip')

        # Unknown extension
        print(mimetypes.guess_type("file.xyz"))       
        # Returns: (None, None)

    """

    if media_type not in ("image/jpeg", "image/png", "image/gif", "image/webp"):
        raise ValueError(f"Unsupported image type: {media_type}")   #like C++, try/except -> throw


    """
        Path(path).read_bytes()  -->  opens the image file and reads its raw binary content
        base64.standard-b64encode()  -->  encodes the binary content to 64 "safe" text characters (A-Z, a-z, 0-9, + ,/)
        .decode("utf-8")  -->  converts the base64 datatype to python string which is compatible to send to Anthropic, utf-8 is the 
    """
    data = base64.standard_b64encode(Path(path).read_bytes()).decode("utf-8")
    return data, media_type

# Sending message to Anthropic
def detect_ingredients (image_path: str) -> list[dict]: 
    client = anthropic.Anthropic()

    image_data, media_type = encode_image(image_path)

    message = client.messages.create( 
        model = "claude-opus-5",
        max_tokens = 1024,
        messages = [
            {
                "role" : "user",
                "content" : [
                    {
                        "type" : "image",
                        "source" : {
                            "type" : "base64",
                            "media_type" : media_type,
                            "data" : image_data,
                        },
                    },
                    {"type" : "text", "text" : PROMPT},
                ]
            }
        ]
    )

    raw_text = ""
    for block in message.content:
        if block.type == "text":
            raw_text = block.text
            break
    raw_text = raw_text.strip()
    

    if raw_text.startswith("```"):
        raw_text = raw_text.strip ("`")
        if raw_text.startswith("json"):
            raw_text = raw_text[4:].strip()

    try:
        items = json.loads(raw_text)

    except json.JSONDecodeError as e:
        raise ValueError( 
            f"Model output wasn't valid JSON, check it manually:\n {raw_text}"
        ) from e
    return items

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print (f"Usage: python vlm-baseline-test.py path/to/photo.jpg")
        sys.exit(1)

results = detect_ingredients(sys.argv[1])
print(json.dumps(results, indent=2))