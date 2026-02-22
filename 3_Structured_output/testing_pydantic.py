from langchain_groq import ChatGroq
from typing import TypedDict,Annotated,Literal,Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv
load_dotenv()


class Review(BaseModel):
    summary: str = Field(..., description="A brief summary of the review")
    sentiment: Literal["pos", "neg", "neutral"] = Field(..., description="The overall sentiment of the review (positive, negative, neutral)")
    name: Optional[str] = Field(default=None, description="The name of the reviewer")
    rating: str = Field(..., description="The rating given by the reviewer (1-5)")
    pros: str = Field(..., description="The positive aspects mentioned in the review")
    cons: str = Field(..., description="The negative aspects mentioned in the review")
    key_points: list[str] = Field(..., description="The key points highlighted in the review, e.g. ['point 1', 'point 2', 'point 3']")


review_text_1="""
The original PlayStation was a groundbreaking console that completely changed the gaming landscape when it launched. Sony managed to deliver an experience that felt truly next-generation, with CD-based games that offered cinematic storytelling and 3D graphics that were genuinely impressive for their time. The controller, while simple by today's standards, was comfortable and intuitive. The library of games was absolutely massive, covering every genre imaginable.
Pros: Huge game library, affordable game prices due to CD format, excellent third-party support, iconic titles like Final Fantasy VII and Metal Gear Solid, reliable hardware build, great value for money.
Cons: No analog sticks on the original controller, memory cards were required and sold separately, loading times could be frustrating, 3D graphics have aged very poorly, no built-in save storage.
Review by Wasib
"""
model=ChatGroq(model='llama-3.3-70b-versatile')

model_with_op=model.with_structured_output(Review)

response=model_with_op.invoke(review_text_1)
print(response)
