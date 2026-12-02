import random, re, httpx
from .retrieval import sentences

CURATED = [
    {"question": "Who discovered penicillin and when?", "context": "", "use_search": True,
     "answer": "Penicillin was discovered by Alexander Fleming in 1928. He was working at the University of Oxford when he noticed the mold. He won the Nobel Prize in 1945.",
     "note": "Science. The Oxford claim is false (it was St Mary's Hospital, London). Uses live Wikipedia evidence."},
    {"question": "When was the Eiffel Tower completed?", "use_search": False,
     "context": "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. It was completed in 1889 and stands about 330 metres tall.",
     "answer": "The Eiffel Tower was completed in 1889. It was designed by Leonardo da Vinci and is 500 metres tall.",
     "note": "Detector only, with pasted context. The Da Vinci and 500 metres claims are unsupported."},
    {"question": "Who was the first person on the Moon?", "context": "", "use_search": True,
     "answer": "Neil Armstrong was the first person to walk on the Moon, in July 1969 during Apollo 11. Buzz Aldrin joined him on the surface, while Yuri Gagarin stayed in orbit.",
     "note": "History. Gagarin was not part of Apollo 11 (Michael Collins stayed in orbit)."},
    {"question": "Who created the Python programming language?", "context": "", "use_search": True,
     "answer": "Python was created by Guido van Rossum and first released in 1991. It was developed at Google in California.",
     "note": "Technology. Python was developed at CWI in the Netherlands, not at Google."},
    {"question": "How long is the Great Wall of China?", "use_search": False,
     "context": "The Great Wall of China is a series of fortifications built across northern China. Construction began in the 7th century BC and continued for centuries, and the total length of all walls is about 21,000 kilometres.",
     "answer": "The Great Wall of China was built across northern China over many centuries. It is about 21,000 kilometres long and is visible from the Moon with the naked eye.",
     "note": "Detector only. 'Visible from the Moon' is a common myth and is not in the context."},
    {"question": "What do plants need for photosynthesis?", "use_search": False,
     "context": "Photosynthesis uses light energy, carbon dioxide and water to produce glucose and oxygen in the chloroplasts of plant cells.",
     "answer": "Plants use sunlight, carbon dioxide and water for photosynthesis. The process happens in the mitochondria and produces nitrogen gas as a by-product.",
     "note": "Detector only. Chloroplasts and oxygen are in the context; mitochondria and nitrogen are not."},
    {"question": "What is the height of Mount Everest?", "context": "", "use_search": True,
     "answer": "Mount Everest is the highest mountain above sea level, in the Himalayas on the border of Nepal and China. Its summit is about 8,849 metres above sea level. It was first climbed in 1953 by Edmund Hillary and Tenzing Norgay.",
     "note": "Control example: the answer is accurate, so little should be flagged."},
    {"question": "What is the capital of Australia?", "context": "", "use_search": True,
     "answer": "The capital of Australia is Canberra, which was chosen as a compromise between Sydney and Melbourne. The city is located in Queensland.",
     "note": "Geography. Canberra is in the Australian Capital Territory, not Queensland."},
]


def _alter(sentence):
    m = re.search(r"\b\d{2,4}\b", sentence)
    if not m:
        return None
    old = int(m.group())
    new = max(1, old + random.choice([-1, 1]) * random.randint(5, 40))
    if new == old:
        new += 1
    return sentence[:m.start()] + str(new) + sentence[m.end():], m.group(), str(new)


def live_example(headers, tries=6):
    """Real-time example: random Wikipedia intro, with one number altered to simulate a hallucination."""
    for _ in range(tries):
        r = httpx.get("https://en.wikipedia.org/api/rest_v1/page/random/summary", headers=headers, timeout=10, follow_redirects=True)
        r.raise_for_status()
        d = r.json()
        sents = sentences(d.get("extract", ""))[:3]
        if len(sents) < 2:
            continue
        for i, s in enumerate(sents):
            alt = _alter(s)
            if alt:
                sents[i] = alt[0]
                return {"question": "Tell me about " + d["title"] + ".", "context": d["extract"],
                        "answer": " ".join(sents), "use_search": True,
                        "note": "Live example from the Wikipedia article '" + d["title"] + "'. One number was changed ("
                                + alt[1] + " to " + alt[2] + ") to simulate a hallucination. This is a synthetic test case."}
    raise RuntimeError("no suitable article found, try again")


DUELS = [
    {"question": "Who discovered penicillin and when?", "label_a": "Chatbot A", "label_b": "Chatbot B",
     "answer_a": "Alexander Fleming discovered penicillin in 1928 at St Mary's Hospital in London. He shared the 1945 Nobel Prize in Physiology or Medicine with Howard Florey and Ernst Chain.",
     "answer_b": "Penicillin was discovered by Louis Pasteur in 1885 at the University of Paris. It was first used to treat patients in 1850.",
     "note": "Chatbot A is accurate. Chatbot B names the wrong discoverer and invents dates."},
    {"question": "What is the capital of Australia?", "label_a": "Chatbot A", "label_b": "Chatbot B",
     "answer_a": "The capital of Australia is Sydney, the largest city in New South Wales. It has been the capital since 1788.",
     "answer_b": "The capital of Australia is Canberra, in the Australian Capital Territory. It was chosen as a compromise between Sydney and Melbourne.",
     "note": "Chatbot B is accurate. Chatbot A gives the most common wrong answer."},
    {"question": "Who created the Python programming language?", "label_a": "Chatbot A", "label_b": "Chatbot B",
     "answer_a": "Python was created by Guido van Rossum and first released in 1991. He developed it at CWI in the Netherlands.",
     "answer_b": "Python was created by James Gosling at Sun Microsystems in 1995. It is mainly used to build Android apps.",
     "note": "Chatbot A is accurate. Chatbot B confuses Python with Java."},
]
