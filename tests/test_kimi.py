from openai import OpenAI
import os
import time
from dotenv import load_dotenv
load_dotenv()
client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
)
prompt = """{
  "title": "",
  "hook": "",
  "total_duration": 30,
  "scenes": [
    {
      "scene_id": "",
      "start_time": 0,
      "end_time": 5,
      "character_consistency": [],
      "visual_prompt": "",
      "camera_motion": "",
      "narration": ""
    }
  ]
}"""
for attempt in range(5):
    try:
        response = client.chat.completions.create(
            model="moonshotai/kimi-k2.6:free",
            messages=[
                {
                    "role": "user",
                    "content": "hello",
                    # "role": "system",
                    # "content": "You are Kimi, a storytelling assistant that helps create engaging video narratives. Given the user's prompt, you will generate a structured JSON output that includes a title, hook, total duration, and a list of scenes. Each scene should have a unique scene_id, start_time, end_time, character_consistency notes, visual_prompt description, camera_motion details, and narration text. Ensure that the generated content is creative and adheres to the specified format."
                }
            ],
            max_tokens=500,
        )

        print(response.choices[0].message.content)
        break

    except Exception as e:
        print(f"Attempt {attempt+1}: {e}")
        time.sleep(5)