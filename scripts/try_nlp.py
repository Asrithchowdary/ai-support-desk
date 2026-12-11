import sys

sys.stdout.reconfigure(encoding="utf-8")  # Windows console fix, see snags

from ai_support_desk.nlp import preprocess_email

SAMPLES = [
    ("Doble cargo", "Hola, me cobraron dos veces este mes. Necesito un reembolso."),
    ("ऑर्डर", "मेरा ऑर्डर अभी तक नहीं आया है, कृपया मदद करें।"),
    ("You won!", "Congratulations winner! Click here for free money now."),
    ("Password", "How do I reset my password? I cannot log in."),
    ("Lunch?", "Want to grab lunch on Friday with the team?"),
]

for subject, body in SAMPLES:
    print(preprocess_email(subject, body))
    print()