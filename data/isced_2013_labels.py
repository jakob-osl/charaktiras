# Map ISCED field codes to field names and descriptive keywords.

ISCED_LABELS = {
    "01": {
        "name": "Education",
        "description": "education science, pedagogy, teaching, learning theory, didactics, curriculum development, instructional design, teacher training, educational psychology, schooling systems, classroom methods"
    },
    "02": {
        "name": "Arts and Humanities",
        "description": "arts, literature, philosophy, history, languages, linguistics, cultural studies, music, theater, visual arts, film studies, ethics, religion, archaeology"
    },
    "03": {
        "name": "Social Sciences, Journalism and Information",
        "description": "social sciences, sociology, political science, economics, journalism, media studies, communication, information science, human geography, international relations, public opinion, society and behavior"
    },
    "04": {
        "name": "Business, Administration and Law",
        "description": "business, management, administration, finance, accounting, marketing, entrepreneurship, human resources, logistics, law, legal systems, corporate governance, taxation"
    },
    "05": {
        "name": "Natural Sciences, Mathematics and Statistics",
        "description": "natural sciences, physics, chemistry, biology, mathematics, statistics, scientific research, laboratory science, data analysis, theoretical science, environmental science"
    },
    "06": {
        "name": "Information and Communication Technologies (ICT)",
        "description": "information technology, computer science, software engineering, programming, algorithms, artificial intelligence, machine learning, data structures, databases, networks, cybersecurity"
    },
    "07": {
        "name": "Engineering, Manufacturing and Construction",
        "description": "engineering, mechanical engineering, electrical engineering, civil engineering, manufacturing, industrial production, robotics, construction, materials science, infrastructure, design engineering"
    },
    "08": {
        "name": "Agriculture, Forestry, Fisheries and Veterinary",
        "description": "agriculture, farming, forestry, fisheries, veterinary medicine, animal science, crop production, soil science, environmental land management, agronomy"
    },
    "09": {
        "name": "Health and Welfare",
        "description": "healthcare, medicine, nursing, public health, psychology (clinical), therapy, social work, welfare services, mental health, patient care, epidemiology"
    },
    "10": {
        "name": "Services",
        "description": "services, tourism, hospitality, hotel management, transportation, security services, military, personal services, sports, leisure, cleaning, hairdressing, customer service"
    }
}

FLAT_LABEL_TEXTS = {
    code: f"{v['name']}. {v['description']}"
    for code, v in ISCED_LABELS.items()
}