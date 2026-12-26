"""Corrections du bloc 0 pour le code Jericho de JitRL.

A lancer une fois depuis le dossier Jericho :
    python corrections_bloc0.py

Le script verifie d'abord que chaque passage a modifier est bien present.
S'il en manque un, il s'arrete sans rien ecrire. Il peut etre relance sans
risque : une correction deja faite est simplement signalee.
"""
import sys
from pathlib import Path

# (fichier, description, texte d'origine, nouveau texte)
CORRECTIONS = [
    # --- 1. Bonus d'exploration alpha : 5 dans l'article, 1 dans le code ---
    (
        "main.py",
        "option --exploration_alpha (5, comme dans l'article)",
        """    parser.add_argument('--use_history_prompt', default=True""",
        """    parser.add_argument('--exploration_alpha', default=5.0, type=float, help="UCB exploration bonus (alpha in the paper, Table 10).")
    parser.add_argument('--llm_reasoning', type=str, default='off', choices=['off', 'on', 'default'], help="Reasoning mode of the LLM: off, on, or the provider's default.")
    parser.add_argument('--use_history_prompt', default=True""",
    ),
    (
        "main.py",
        "transmission du mode de reflexion aux appels LLM",
        """    args = parse_args()
    os.makedirs(args.output_path, exist_ok=True)
""",
        """    args = parse_args()
    os.environ['LLM_REASONING'] = args.llm_reasoning
    os.makedirs(args.output_path, exist_ok=True)
""",
    ),
    # --- 2. Appels au LLM : mode de reflexion et reponses vides ---
    (
        "src/openai_helpers.py",
        "reglage du mode de reflexion",
        """            if response_format:
                create_params["response_format"] = response_format
""",
        """            if response_format:
                create_params["response_format"] = response_format

            # Same reasoning setting for every method (see --llm_reasoning)
            reasoning_mode = os.getenv("LLM_REASONING", "default")
            if reasoning_mode in ("on", "off"):
                create_params["extra_body"] = {"reasoning": {"enabled": reasoning_mode == "on"}}
""",
    ),
    (
        "src/openai_helpers.py",
        "nouvel essai si la reponse est vide",
        """            return res
""",
        """            # An empty answer would crash the agent or silently become "look": retry
            content = res.choices[0].message.content if res.choices else None
            if not content:
                print(f"[EMPTY_RESPONSE] The LLM returned no text ({n_attempts_remaining - 1} attempts remaining)", flush=True)
                continue

            return res
""",
    ),
    # --- 2 bis. Delai maximum par appel, et une ligne de suivi par appel ---
    (
        "src/openai_helpers.py",
        "outil de delai maximum",
        """encoding = tiktoken.get_encoding("cl100k_base")
""",
        """encoding = tiktoken.get_encoding("cl100k_base")

def call_with_deadline(request, seconds, label):
    \"\"\"Run an API request, give up after `seconds`, and print how long it took.

    The request runs in a separate thread, so that a server that never answers
    cannot freeze the whole run. The caller's retry loop then tries again.
    \"\"\"
    box = queue.Queue()

    def worker():
        try:
            box.put((True, request()))
        except BaseException as e:
            box.put((False, e))

    start = time.time()
    threading.Thread(target=worker, daemon=True).start()
    try:
        ok, value = box.get(timeout=seconds)
    except queue.Empty:
        print(f"[TIMEOUT] {label}: no answer after {seconds}s", flush=True)
        raise openai.OpenAIError(f"{label}: no answer after {seconds}s") from None
    if not ok:
        raise value
    usage = getattr(value, "usage", None)
    print(f"[CALL] {label} | {time.time() - start:.1f}s | "
          f"in {getattr(usage, 'prompt_tokens', '?')} | out {getattr(usage, 'completion_tokens', '?')} | "
          f"{getattr(value, 'provider', '?')}", flush=True)
    return value
""",
    ),
    (
        "src/openai_helpers.py",
        "imports pour le delai maximum",
        """import time
from typing import Mapping
""",
        """import time
import queue
import threading
from typing import Mapping
""",
    ),
    (
        "src/openai_helpers.py",
        "delai maximum pour les appels au LLM",
        """            res = client.chat.completions.create(**create_params)
<VIDE>
            # An empty answer""".replace("<VIDE>", " " * 12),
        """            # The step evaluator writes long answers: give it more time
            deadline = 600 if create_params.get("max_tokens", 0) > 5000 else 90
            res = call_with_deadline(
                lambda: client.with_options(timeout=deadline, max_retries=0).chat.completions.create(**create_params),
                deadline, "LLM")
<VIDE>
            # An empty answer""".replace("<VIDE>", " " * 12),
    ),
    (
        "src/openai_helpers.py",
        "delai maximum pour les embeddings",
        """            response = client.embeddings.create(
                model=model,
                input=text
            )
""",
        """            response = call_with_deadline(
                lambda: client.with_options(timeout=30, max_retries=0).embeddings.create(model=model, input=text),
                30, "embedding")
""",
    ),
    # --- 3. Ordre des actions : seed fixe au lieu de l'horloge ---
    (
        "src/jitrl_agent.py",
        "melange des actions controle par --seed",
        """            rng = random.Random(time.time_ns())
            rng.shuffle(valid_actions)
""",
        """            random.shuffle(valid_actions)  # seeded by --seed in evaluation.py
""",
    ),
    # --- 4. JitRL : pas de plantage si un appel au LLM echoue ---
    (
        "src/jitrl_agent.py",
        "pas de plantage si le LLM ne repond pas",
        """            full_response = ""
            action_text = "look" # Default action
""",
        """            full_response = ""
            options_with_logits = {}
            action_text = "look" # Default action
""",
    ),
    # --- 5. AWM : meme liste d'actions valides que JitRL ---
    (
        "src/awm_agent.py",
        "import de random",
        """from .openai_helpers import chat_completion_with_retries
""",
        """import random
from .openai_helpers import chat_completion_with_retries
""",
    ),
    (
        "src/awm_agent.py",
        "preparation de la liste des actions valides",
        """        # Build user prompt
        user_prompt = f\"\"\"
{workflow_section}
""",
        """        # Give AWM the same list of valid actions as JitRL, for a fair comparison
        valid_actions = info.get('valid', []) if (info and self.args.use_valid_actions) else None
        valid_actions_text = ""
        if valid_actions:
            valid_actions = valid_actions[:]
            random.shuffle(valid_actions)
            valid_actions_text = (
                f"REFERENCE ACTIONS (ONLY VALID ACTIONS):\\n{valid_actions}\\n\\n"
                "**STRICT REQUIREMENT**: You MUST select your action EXCLUSIVELY from this list. "
                "Any action not in this list is INVALID. The list is unordered."
            )

        # Build user prompt
        user_prompt = f\"\"\"
{workflow_section}
""",
    ),
    (
        "src/awm_agent.py",
        "ajout de la liste au prompt d'AWM",
        """- Keep commands simple (1-3 words)

Your response MUST""",
        """- Keep commands simple (1-3 words)

{valid_actions_text}

Your response MUST""",
    ),
    (
        "src/awm_agent.py",
        "limite de tokens identique a celle de JitRL",
        """            max_tokens=400,
            temperature=self.args.llm_temperature,""",
        """            max_tokens=3000,
            temperature=self.args.llm_temperature,""",
    ),
    (
        "src/awm_agent.py",
        "lecture de l'action meme si elle est ecrite en gras",
        """        for line in lines:
            if line.upper().startswith("ACTION:"):""",
        """        for line in lines:
            line = line.replace('*', '').strip()
            if line.upper().startswith("ACTION:"):""",
    ),
]


def lire(chemin):
    """Lit un fichier et indique s'il utilise les fins de ligne Windows."""
    brut = chemin.read_bytes().decode("utf-8")
    return brut.replace("\r\n", "\n"), "\r\n" in brut


def main():
    if not Path("main.py").exists() or not Path("src/awm_agent.py").exists():
        sys.exit("Lance ce script depuis le dossier Jericho (celui qui contient main.py).")

    fichiers, problemes = {}, []
    for nom, description, avant, apres in CORRECTIONS:
        if nom not in fichiers:
            fichiers[nom] = list(lire(Path(nom)))
        texte = fichiers[nom][0]
        if apres in texte:
            print(f"[deja fait] {nom} : {description}")
        elif texte.count(avant) == 1:
            fichiers[nom][0] = texte.replace(avant, apres)
            print(f"[ok]        {nom} : {description}")
        else:
            problemes.append(f"{nom} : {description}")

    if problemes:
        print("\nAUCUN fichier n'a ete modifie. Passages introuvables :")
        for p in problemes:
            print(" -", p)
        sys.exit(1)

    for nom, (texte, windows) in fichiers.items():
        if windows:
            texte = texte.replace("\n", "\r\n")
        Path(nom).write_bytes(texte.encode("utf-8"))
    print("\nToutes les corrections sont en place.")


if __name__ == "__main__":
    main()
