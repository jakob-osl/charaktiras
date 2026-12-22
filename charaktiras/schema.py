# Define persona fields, describe them in prompts, and validate generated records.

from collections import Counter
import json
from typing import Any, Dict, List


def _value(value: Any, description: str = "") -> Dict[str, Any]:
    item = {"value": value}
    if description:
        item["description"] = description
    return item


PERSONA_SCHEMA = [
    {
        "name": "country",
        "json_type": "string",
        "description": "Country context for the persona. Must exactly match the sampled country.",
    },
    {
        "name": "age_band",
        "json_type": "string",
        "description": "Age range for the student.",
        "allowed_values": [
            _value("17-19"),
            _value("20-22"),
            _value("23-29"),
            _value("30+"),
        ],
    },
    {
        "name": "gender",
        "json_type": "string",
        "description": "Student gender.",
        "allowed_values": [
            _value("male"),
            _value("female"),
            _value("non-binary"),
            _value("prefer not to say"),
        ],
    },
    {
        "name": "native_language",
        "json_type": "string",
        "description": "Primary language the student grew up speaking.",
    },
    {
        "name": "work_hours_band",
        "json_type": "string",
        "description": "Weekly paid-work commitment while studying.",
        "allowed_values": [
            _value("0", "does not work for pay while studying"),
            _value("1-10", "light paid work"),
            _value("11-20", "moderate paid work"),
            _value("21+", "heavy paid work commitment"),
        ],
    },
    {
        "name": "isced_level",
        "json_type": "integer",
        "description": "ISCED 2011 tertiary education level for the student.",
        "allowed_values": [
            _value(6, "Bachelor's or equivalent level"),
            _value(7, "Master's or equivalent level"),
            _value(8, "Doctoral or equivalent level"),
        ],
    },
    {
        "name": "study_mode",
        "json_type": "string",
        "description": "Whether the student studies full-time or part-time.",
        "allowed_values": [
            _value("full-time"),
            _value("part-time"),
        ],
    },
    {
        "name": "semester_or_year",
        "json_type": "string",
        "description": "Current stage in the student's program.",
        "allowed_values": [
            _value("year 1", "first year of study"),
            _value("year 2", "second year of study"),
            _value("year 3", "third year of study"),
            _value("year 4+", "fourth year or later"),
            _value("graduate", "graduate-level study stage"),
        ],
    },
    {
        "name": "isced_f_2digit",
        "json_type": "string",
        "description": "Two-digit ISCED-F field code. Must exactly match the sampled field code.",
    },
    {
        "name": "institution_type",
        "json_type": "string",
        "description": "Broad type of higher education institution.",
        "allowed_values": [
            _value("university", "research or comprehensive university"),
            _value("applied sciences", "applied sciences or polytechnic institution"),
            _value("college", "college or smaller tertiary institution"),
            _value("VET", "vocational education and training institution"),
        ],
    },
    {
        "name": "international_student",
        "json_type": "boolean",
        "description": "Whether the student studies outside their home-country context.",
    },
    {
        "name": "gpa_band",
        "json_type": "string",
        "description": "Overall academic performance band inferred from the supplied grades.",
        "allowed_values": [
            _value("low", "weaker academic performance"),
            _value("mid", "average or mixed academic performance"),
            _value("high", "strong academic performance"),
        ],
    },
    {
        "name": "critical_thinking_band",
        "json_type": "string",
        "description": "Relative strength of analysis, reasoning, and critique.",
        "allowed_values": [
            _value("low", "limited strength in this area"),
            _value("mid", "moderate or developing strength in this area"),
            _value("high", "clear strength in this area"),
        ],
    },
    {
        "name": "collaboration_band",
        "json_type": "string",
        "description": "Relative strength of teamwork and peer interaction.",
        "allowed_values": [
            _value("low", "limited strength in this area"),
            _value("mid", "moderate or developing strength in this area"),
            _value("high", "clear strength in this area"),
        ],
    },
    {
        "name": "self_regulation_band",
        "json_type": "string",
        "description": "Relative strength of planning, persistence, and independent study habits.",
        "allowed_values": [
            _value("low", "limited strength in this area"),
            _value("mid", "moderate or developing strength in this area"),
            _value("high", "clear strength in this area"),
        ],
    },
    {
        "name": "digital_literacy_band",
        "json_type": "string",
        "description": "Relative confidence with digital tools and online learning resources.",
        "allowed_values": [
            _value("low", "limited strength in this area"),
            _value("mid", "moderate or developing strength in this area"),
            _value("high", "clear strength in this area"),
        ],
    },
    {
        "name": "ai_literacy_band",
        "json_type": "string",
        "description": "Relative familiarity with AI tools and concepts.",
        "allowed_values": [
            _value("low", "limited strength in this area"),
            _value("mid", "moderate or developing strength in this area"),
            _value("high", "clear strength in this area"),
        ],
    },
    {
        "name": "Completed Courses with Grades",
        "json_type": "array",
        "description": "Courses the student has completed, paired with the exact supplied grade multiset.",
        "items": {
            "json_type": "object",
            "fields": [
                {
                    "name": "course",
                    "json_type": "string",
                    "description": "Realistic course name aligned with the student's field.",
                },
                {
                    "name": "grade",
                    "json_type": "integer",
                    "description": "Course grade using 1 as best and 4 as worst.",
                    "allowed_values": [
                        _value(1, "best grade"),
                        _value(2, "strong grade"),
                        _value(3, "satisfactory grade"),
                        _value(4, "weak passing grade"),
                    ],
                },
            ],
        },
    },
    {
        "name": "Education History",
        "json_type": "string",
    },
    {
        "name": "Skills and Interests",
        "json_type": "string",
    },
    {
        "name": "Weaknesses and Challenges",
        "json_type": "string",
    },
    {
        "name": "Work Experience",
        "json_type": "string",
    },
    {
        "name": "Hobbies",
        "json_type": "string",
    },
    {
        "name": "Learning Style and Preferences",
        "json_type": "string",
    },
    {
        "name": "Family and Background",
        "json_type": "string",
    },
    {
        "name": "persona_stub",
        "json_type": "string",
    },
]


def _allowed_values(field: Dict[str, Any]) -> List[Any]:
    return [item["value"] for item in field.get("allowed_values", [])]


def _format_literal(value: Any) -> str:
    return json.dumps(value) if isinstance(value, str) else str(value)


def _format_allowed_values(field: Dict[str, Any]) -> str:
    parts = []
    for item in field.get("allowed_values", []):
        description = item.get("description")
        if description:
            parts.append(f"{_format_literal(item['value'])}: {description}")
        else:
            parts.append(_format_literal(item["value"]))
    return "; ".join(parts)


def _format_field(field: Dict[str, Any]) -> List[str]:
    field_header = f"- {field['name']} ({field['json_type']})"
    if field.get("description"):
        field_header = f"{field_header}: {field['description']}"
    lines = [field_header]
    if field.get("allowed_values"):
        lines.append(f"  Allowed values: {_format_allowed_values(field)}")
    if field.get("items"):
        item_parts = []
        for item_field in field["items"].get("fields", []):
            item_text = f"{item_field['name']} ({item_field['json_type']})"
            if item_field.get("description"):
                item_text = f"{item_text}: {item_field['description']}"
            if item_field.get("allowed_values"):
                item_text = f"{item_text} Allowed values: {_format_allowed_values(item_field)}"
            item_parts.append(item_text)
        lines.append(f"  Array item fields: {'; '.join(item_parts)}")
    return lines


def format_persona_schema() -> str:
    lines = []
    for field in PERSONA_SCHEMA:
        lines.extend(_format_field(field))
    return "\n".join(lines)


PERSONA_FIELDS = [field["name"] for field in PERSONA_SCHEMA]
PERSONA_SCHEMA_BY_FIELD = {field["name"]: field for field in PERSONA_SCHEMA}
PERSONA_SCHEMA_PROMPT = format_persona_schema()
ENUMS = {
    field["name"]: set(_allowed_values(field))
    for field in PERSONA_SCHEMA
    if field.get("allowed_values")
}
STRING_FIELDS = {
    field["name"]
    for field in PERSONA_SCHEMA
    if field["json_type"] == "string"
}


def _validate_field_type(name: str, value: Any, json_type: str) -> List[str]:
    if json_type == "string":
        if not isinstance(value, str) or not value.strip():
            return [f"{name} must be a non-empty string"]
    elif json_type == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return [f"{name} must be an integer"]
    elif json_type == "boolean":
        if not isinstance(value, bool):
            return [f"{name} must be boolean"]
    return []


def _array_item_fields(field_name: str) -> Dict[str, Dict[str, Any]]:
    field = PERSONA_SCHEMA_BY_FIELD[field_name]
    return {
        item_field["name"]: item_field
        for item_field in field["items"].get("fields", [])
    }


def validate_persona(
    persona: Any,
    *,
    expected_country: str,
    expected_isced_code: str,
    expected_grades: List[int],
) -> List[str]:
    errors: List[str] = []

    if not isinstance(persona, dict):
        return [f"persona must be a JSON object, got {type(persona).__name__}"]

    expected_keys = set(PERSONA_FIELDS)
    actual_keys = set(persona.keys())
    missing = sorted(expected_keys - actual_keys)
    extra = sorted(actual_keys - expected_keys)
    if missing:
        errors.append(f"missing keys: {', '.join(missing)}")
    if extra:
        errors.append(f"extra keys: {', '.join(extra)}")

    for field in PERSONA_SCHEMA:
        name = field["name"]
        if name not in persona:
            continue

        errors.extend(_validate_field_type(name, persona[name], field["json_type"]))

        allowed_values = _allowed_values(field)
        if allowed_values and persona[name] not in allowed_values:
            allowed_text = ", ".join(str(value) for value in allowed_values)
            errors.append(f"{name} must be one of: {allowed_text}")

    if persona.get("country") != expected_country:
        errors.append(f"country must be {expected_country!r}")

    if str(persona.get("isced_f_2digit")) != str(expected_isced_code):
        errors.append(f"isced_f_2digit must be {expected_isced_code!r}")

    if "Completed Courses with Grades" in persona:
        courses = persona["Completed Courses with Grades"]
        if not isinstance(courses, list):
            errors.append("Completed Courses with Grades must be a list")
        else:
            course_fields = _array_item_fields("Completed Courses with Grades")
            expected_course_keys = set(course_fields)
            grades = []
            for idx, course in enumerate(courses):
                if not isinstance(course, dict):
                    errors.append(f"Completed Courses with Grades[{idx}] must be an object")
                    continue
                if set(course.keys()) != expected_course_keys:
                    errors.append(f"Completed Courses with Grades[{idx}] must contain only course and grade")

                for key, field in course_fields.items():
                    error_name = f"Completed Courses with Grades[{idx}].{key}"
                    field_errors = _validate_field_type(error_name, course.get(key), field["json_type"])
                    errors.extend(field_errors)
                    allowed_values = _allowed_values(field)
                    if not field_errors and allowed_values and course.get(key) not in allowed_values:
                        allowed_text = ", ".join(str(value) for value in allowed_values)
                        errors.append(f"{error_name} must be one of: {allowed_text}")

                grade = course.get("grade")
                if (
                    not isinstance(grade, bool)
                    and isinstance(grade, int)
                    and grade in _allowed_values(course_fields["grade"])
                ):
                    grades.append(grade)

            if Counter(grades) != Counter(expected_grades):
                errors.append(f"course grades must match exactly: {expected_grades}")

    return errors
