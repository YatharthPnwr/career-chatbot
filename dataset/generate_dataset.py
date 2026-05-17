"""
generate_dataset.py
--------------------
Generates a synthetic labeled dataset for the Interest Classifier.
Each entry is a short student response sentence mapped to one of 8 career streams.

Streams:
  0 - Civil Engineering
  1 - Mechanical Engineering
  2 - Electrical Engineering
  3 - Computer Science Engineering (CSE)
  4 - Biology (Pure Science)
  5 - Chemistry (Pure Science)
  6 - Physics (Pure Science)
  7 - Management (BBA/MBA)

Run: python dataset/generate_dataset.py
Output: dataset/career_dataset.csv
"""

import csv
import random
import os

# ---------------------------------------------------------------------------
# Raw sentence templates per stream
# ---------------------------------------------------------------------------
STREAM_SENTENCES = {
    "Civil Engineering": [
        "I love looking at buildings and imagining how they were constructed.",
        "I find it fascinating how bridges stay standing under so much weight.",
        "I enjoy visiting construction sites and watching how structures come up.",
        "I often wonder how cities plan roads and drainage systems.",
        "I like drawing floor plans and layouts of houses for fun.",
        "I enjoy understanding how dams are built to control water flow.",
        "I am interested in how ancient monuments were built without modern tools.",
        "I like understanding soil types and why buildings need strong foundations.",
        "I enjoy learning about earthquake-resistant building designs.",
        "I find urban planning and smart city concepts very interesting.",
        "I like thinking about how highways are designed for maximum traffic flow.",
        "I enjoy watching documentaries about massive infrastructure projects.",
        "I find concrete mixing ratios and material strength very interesting.",
        "I like the idea of designing public parks and community spaces.",
        "I am curious about how tunnels are dug through mountains.",
        "I enjoy sketching architectural designs in my free time.",
        "I find the science of surveying land and mapping terrain fascinating.",
        "I like understanding how water supply networks are designed for cities.",
        "I am interested in sustainable construction and green building practices.",
        "I enjoy reading about famous civil engineers and their projects.",
    ],
    "Mechanical Engineering": [
        "I love taking apart machines to see how they work inside.",
        "I enjoy understanding how a car engine converts fuel into motion.",
        "I find the working of gears and pulleys really fascinating.",
        "I like building small mechanical models and robots as a hobby.",
        "I am curious about how jet engines generate so much thrust.",
        "I enjoy watching videos about how manufacturing plants operate.",
        "I find thermodynamics and how heat engines work very interesting.",
        "I like designing things that move or have mechanical parts.",
        "I am interested in robotics and automation in factories.",
        "I enjoy learning about how turbines generate electricity from steam.",
        "I find fluid mechanics and pipe flow problems interesting to solve.",
        "I like the idea of designing tools that make human work easier.",
        "I am curious about 3D printing and how it changes manufacturing.",
        "I enjoy understanding how refrigeration and air conditioning systems work.",
        "I like experimenting with levers and mechanical advantage concepts.",
        "I find crash testing and vehicle safety design very fascinating.",
        "I am interested in how prosthetics and mechanical limbs are designed.",
        "I enjoy disassembling household appliances to understand their mechanism.",
        "I like learning about material science and strength of metals.",
        "I find the working of hydraulic systems and brakes very interesting.",
    ],
    "Electrical Engineering": [
        "I enjoy building simple circuits with LEDs and resistors.",
        "I find it fascinating how electricity is generated and distributed.",
        "I like understanding how transformers step up and step down voltage.",
        "I am curious about how solar panels convert sunlight into electricity.",
        "I enjoy experimenting with batteries and measuring voltage and current.",
        "I find signal processing and how radios transmit sound interesting.",
        "I like learning about how electric motors work.",
        "I am interested in power grids and how they keep the lights on.",
        "I enjoy tinkering with Arduino boards and electronic components.",
        "I find the concept of electromagnetic induction really elegant.",
        "I like learning about how electronic chips are manufactured.",
        "I am curious about wireless communication and how WiFi works.",
        "I enjoy debugging circuits when something does not work as expected.",
        "I find renewable energy systems like wind turbines very interesting.",
        "I like understanding how electric vehicles and their batteries work.",
        "I am interested in control systems and automation.",
        "I enjoy learning about semiconductor devices like diodes and transistors.",
        "I find the idea of smart grids and energy management fascinating.",
        "I like learning about sensors and how they measure physical quantities.",
        "I am curious about how MRI machines use magnetic fields.",
    ],
    "Computer Science Engineering": [
        "I spend hours writing code and solving programming challenges online.",
        "I love building small apps and games just for fun.",
        "I find algorithms and data structures very satisfying to learn.",
        "I enjoy understanding how the internet and networking protocols work.",
        "I am fascinated by artificial intelligence and machine learning.",
        "I like designing websites and working on user interfaces.",
        "I enjoy debugging code and finding logical errors.",
        "I find database design and SQL queries really interesting.",
        "I am curious about how operating systems manage resources.",
        "I like learning about cybersecurity and how hackers are stopped.",
        "I enjoy reading about new programming languages and frameworks.",
        "I find cryptography and how data is kept secure very fascinating.",
        "I like the idea of building software that solves real world problems.",
        "I am interested in cloud computing and distributed systems.",
        "I enjoy learning about computer graphics and game development.",
        "I find natural language processing and chatbots very interesting.",
        "I like understanding how search engines rank web pages.",
        "I am curious about blockchain and how decentralized systems work.",
        "I enjoy competitive programming and solving algorithmic puzzles.",
        "I find the concept of neural networks and deep learning fascinating.",
    ],
    "Biology": [
        "I love learning about how the human body works at a cellular level.",
        "I find genetics and how DNA determines our traits fascinating.",
        "I enjoy watching documentaries about animal behavior and ecosystems.",
        "I am curious about how viruses and bacteria affect the human body.",
        "I like doing dissections and studying organ systems in lab.",
        "I find the concept of evolution and natural selection very compelling.",
        "I enjoy learning about photosynthesis and how plants produce energy.",
        "I am interested in medicine and how diseases are treated.",
        "I like learning about biodiversity and endangered species.",
        "I find microbiology and the world of microorganisms fascinating.",
        "I am curious about how vaccines work and how immunity is built.",
        "I enjoy studying ecology and how organisms interact with their environment.",
        "I find cell division and mitosis very interesting to study.",
        "I like understanding hormones and how they regulate body functions.",
        "I am interested in biotechnology and genetic engineering.",
        "I enjoy learning about the nervous system and how the brain works.",
        "I find marine biology and ocean life very fascinating.",
        "I am curious about how stem cells can be used in medicine.",
        "I like studying plants and understanding their biological processes.",
        "I find the study of heredity and genetic disorders very important.",
    ],
    "Chemistry": [
        "I enjoy doing lab experiments and observing chemical reactions.",
        "I find it fascinating how elements combine to form new substances.",
        "I like learning about the periodic table and properties of elements.",
        "I am curious about how medicines are synthesized in a lab.",
        "I enjoy understanding acid-base reactions and titrations.",
        "I find organic chemistry and carbon compounds very interesting.",
        "I like learning about how polymers and plastics are made.",
        "I am interested in electrochemistry and how batteries store energy.",
        "I enjoy studying thermochemistry and energy changes in reactions.",
        "I find the concept of chemical bonding and molecular structure elegant.",
        "I like understanding how fertilizers and pesticides are manufactured.",
        "I am curious about nanotechnology and materials at the atomic scale.",
        "I enjoy learning about environmental chemistry and pollution control.",
        "I find the study of catalysts and how they speed up reactions fascinating.",
        "I like reading about famous chemists and their discoveries.",
        "I am interested in food chemistry and how preservation works.",
        "I enjoy studying spectroscopy and how light interacts with matter.",
        "I find nuclear chemistry and radioactivity very interesting.",
        "I like understanding how soaps and detergents work chemically.",
        "I am curious about how dyes and pigments are chemically produced.",
    ],
    "Physics": [
        "I love solving problems about motion, force, and energy.",
        "I find quantum mechanics and the behavior of particles fascinating.",
        "I enjoy understanding how the universe was formed after the Big Bang.",
        "I like learning about relativity and how time and space are connected.",
        "I am curious about black holes and what happens inside them.",
        "I find optics and how lenses and mirrors work very interesting.",
        "I enjoy experimenting with magnets and studying magnetic fields.",
        "I like understanding wave behavior and interference patterns.",
        "I am interested in nuclear physics and atomic structure.",
        "I find the mathematics behind physical laws very satisfying.",
        "I enjoy learning about thermodynamics and entropy.",
        "I like understanding how lasers work and their applications.",
        "I am curious about dark matter and dark energy in the universe.",
        "I find the study of semiconductors and their band gap interesting.",
        "I like learning about fluid dynamics and Bernoulli's principle.",
        "I am fascinated by how GPS satellites use relativity corrections.",
        "I enjoy reading about CERN and particle physics experiments.",
        "I find the concept of wave-particle duality very thought-provoking.",
        "I like understanding how telescopes and microscopes work.",
        "I am curious about string theory and extra dimensions.",
    ],
    "Management (BBA/MBA)": [
        "I love organizing events and making sure everything runs smoothly.",
        "I find it fascinating how successful companies build their brands.",
        "I enjoy reading about entrepreneurs and how they started their businesses.",
        "I like understanding how markets work and what drives consumer behavior.",
        "I am interested in how companies manage their finances and investments.",
        "I find leadership and team management very interesting topics.",
        "I enjoy debating and persuading others with logical arguments.",
        "I like planning and creating strategies for achieving goals.",
        "I am curious about how advertising campaigns are designed.",
        "I find supply chain management and logistics very interesting.",
        "I like learning about stock markets and how trading works.",
        "I am interested in international business and global trade.",
        "I enjoy learning about human resource management and workplace culture.",
        "I find business analytics and data-driven decision making fascinating.",
        "I like the idea of starting my own business someday.",
        "I am curious about how startups raise funding and grow rapidly.",
        "I enjoy reading business case studies and analyzing what went wrong.",
        "I find corporate social responsibility and ethical business practices important.",
        "I like understanding how pricing strategies affect product sales.",
        "I am interested in project management and how large teams are coordinated.",
    ],
}

# ---------------------------------------------------------------------------
# Augmentation: simple paraphrases to expand dataset size
# ---------------------------------------------------------------------------
PREFIXES = [
    "", "Honestly, ", "To be truthful, ", "I must say that ",
    "From my experience, ", "Growing up, ", "Ever since school, ",
    "In my opinion, ", "I have always felt that ", "One thing I notice is that ",
]

SUFFIXES = [
    "", " I find this truly exciting.", " This really excites me.",
    " I would love to explore this further.", " It genuinely interests me.",
    " I spend a lot of time on this.", " This is something I enjoy a lot.",
]


def augment(sentence):
    """Return a slightly varied version of the sentence."""
    prefix = random.choice(PREFIXES)
    suffix = random.choice(SUFFIXES)
    # lowercase first char after prefix if prefix is non-empty
    if prefix and sentence:
        sentence = sentence[0].lower() + sentence[1:]
    return (prefix + sentence + suffix).strip()


def generate(samples_per_class=60, augment_factor=3, output_path="dataset/career_dataset.csv"):
    """
    Generate the dataset CSV.

    Args:
        samples_per_class: base sentences to include per stream
        augment_factor: how many augmented copies to add per base sentence
        output_path: where to save the CSV
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    rows = []
    label_map = {}

    for label_id, (stream, sentences) in enumerate(STREAM_SENTENCES.items()):
        label_map[label_id] = stream
        # Repeat base sentences if we need more than available
        pool = (sentences * ((samples_per_class // len(sentences)) + 1))[:samples_per_class]
        for sentence in pool:
            rows.append({"text": sentence, "label": label_id, "stream": stream})
            # Add augmented copies
            for _ in range(augment_factor):
                rows.append({"text": augment(sentence), "label": label_id, "stream": stream})

    random.shuffle(rows)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label", "stream"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Dataset] Generated {len(rows)} samples across {len(STREAM_SENTENCES)} streams.")
    print(f"[Dataset] Saved to: {output_path}")
    print(f"[Dataset] Label map: {label_map}")
    return label_map


if __name__ == "__main__":
    generate()
