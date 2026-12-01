from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai_playground.llm import EmptyPromptError


class ActionItem(BaseModel):
    task: str = Field(description="What needs to be done, as one short sentence.")
    owner: str = Field(description="The person or team responsible.")


class DepartmentRisks(BaseModel):
    department: str = Field(description="The department the risks belong to.")
    risks: list[str] = Field(
        description="Blockers or risks raised for this department."
    )


class MeetingNotes(BaseModel):
    title: str = Field(max_length=100, description="A concise title for the meeting.")
    decisions: list[str] = Field(description="The top decisions made in the meeting.")
    risks: list[DepartmentRisks] = Field(
        description="Key blockers or risks, grouped by department."
    )
    action_items: list[ActionItem] = Field(
        description="Action items, each with a clear owner."
    )


class Summary(BaseModel):
    title: str = Field(max_length=100, description="A concise title for the summary.")
    key_points: list[str] = Field(
        max_length=5, description="A list of up to 5 key points from the text."
    )
    sentiment: Literal["positive", "neutral", "negative"] = Field(
        description="The overall sentiment of the text."
    )


class TextRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(
        min_length=10,
        max_length=100_000,
        description="The text to be summarized.",
    )


class SalaryRange(BaseModel):
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    max_amount: Decimal = Field(ge=0, description="Maximum salary")
    min_amount: Decimal = Field(ge=0, description="Minimum salary")
    period: Literal["hourly", "monthly", "yearly"] = "yearly"

    @model_validator(mode="after")
    def validate_salary_bounds(self) -> "SalaryRange":
        if self.min_amount > self.max_amount:
            raise EmptyPromptError("min_amount cannot be greater than max_amount")

        return self


class SkillExperience(BaseModel):
    skill: str = Field(
        description="The skill or group of skills, as written in the posting."
    )
    years: float = Field(
        ge=0,
        description="Minimum years of experience required. Convert months to years (6 months = 0.5).",
    )


class JobPosting(BaseModel):
    title: str = Field(min_length=1, max_length=100, description="A title of the job.")
    company: str = Field(
        min_length=1, max_length=100, description="The company name who posted the job."
    )
    location: str = Field(
        min_length=1, max_length=100, description="The location of where the job is at."
    )
    work_arrangement: Literal["remote", "hybird", "onsite"] = Field(
        description="Primary work arrangements define where a job is performed."
    )
    salary: SalaryRange | None = Field(
        default=None,
        description="Expected compensation range for the role. Only if explicitly stated.",
    )
    required_skills: list[str] = Field(description="Skills required for the role.")
    nice_to_have_skills: list[str] = Field(
        default_factory=list,
        description="Skills that are preferred but not required. Only if explicitly stated.",
    )
    soft_skills: list[str] = Field(
        default_factory=list,
        description="Interpersonal and non-technical attributes (e.g., communication, leadership, adaptability)",
        examples=[["Communication", "Problem-solving", "Teamwork"]],
    )
    education: str | None = Field(
        default=None,
        description="Required or preferred educational background",
    )
    years_of_experience: float | None = Field(
        default=0,
        ge=0,
        le=70,
        multiple_of=0.5,
        description="Years of relevant work experience. Only if explicitly stated.",
    )
    experience_requirements: list[SkillExperience] = Field(
        default_factory=list,
        description="Minimum experience per skill. Only if the posting states a specific amount.",
    )
    employment_type: Literal["full-time", "part-time", "contract", "internship"] = (
        Field(description="The type of employment of the job.")
    )
