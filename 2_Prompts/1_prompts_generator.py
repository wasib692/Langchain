from langchain.prompts import PromptTemplate

# Prompt Template
SUMMARY_TEMPLATE = """You are an expert research paper summarizer with deep knowledge of AI and machine learning.

Your task is to summarize the following research paper in a specific style and length.

Paper Details:
- Title: {title}

Style Instructions:
{style_instruction}

Length Requirements:
{length_instruction}

Please generate a summary that:
1. Follows the specified style exactly
2. Meets the length requirements precisely
3. Captures the key contributions and innovations
4. Explains the significance and impact of the work
5. Uses appropriate terminology for the chosen style

Generate your summary now:"""

template = PromptTemplate(
    template=SUMMARY_TEMPLATE,
    input_variables=["title", "style_instruction", "length_instruction"]
)

template.save("prompt_template.json")