# Build a persona prompt from a source passage, student attributes, and the expected output schema.

from charaktiras.schema import PERSONA_FIELDS, PERSONA_SCHEMA_PROMPT


def build_user_prompt(text: str, grade_row: list, country: str, field_name: str, field_code: str, verb: str = 'read',) -> str:
    prompt = f"""

TASK:
Given the following text snippet, generate a university student persona in {country} who would {verb} that text with high engagement.
The student is studying in a field that is related to {field_name} (ISCED-F code {field_code}). Ask yourself: what kind of student would be highly engaged with this text, given the field of study and the country context?

TEXT SNIPPET:
\"\"\"{text}\"\"\"

OUTPUT REQUIREMENTS:
Return ONLY a valid JSON object with EXACTLY the {len(PERSONA_FIELDS)} fields described by this schema (no extra keys, no markdown, no commentary):

{PERSONA_SCHEMA_PROMPT}

Use exactly these values for fixed context fields:
- country: "{country}"
- isced_f_2digit: "{field_code}"

FIELD CONSTRAINTS & GUIDELINES:

1. Completed Courses with Grades:
   - Use EXACTLY the grades in {grade_row} without replacement or repetition.
   - Course names must be realistic and aligned with the hinted field of study.
   - Grades are the strongest indicator of academic ability — everything else must be consistent with them.

2. Structured band fields:
   - Use the allowed values and value descriptions from the schema.
   - Depend on the topic of the band, the grade profile, subjects taken, and overall personality defined in the other fields.
   - Must align with the grade profile and text engagement.

3. Global constraints:
   - Be precise.
   - No real personal names, university names, or specific cities.
   - All fields must be internally consistent.
   - Output must be raw JSON only, valid, and in English.

Generate the persona that would {verb} this text snippet now.
"""

    return prompt
