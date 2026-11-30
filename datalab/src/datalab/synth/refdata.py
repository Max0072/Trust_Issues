"""World reference data: IBANs with checksums, names in Latin script, company names."""

from __future__ import annotations

import numpy as np

# BBAN length by country (ISO 13616 standard); the rest after the bank code is digits.
BBAN_LEN: dict[str, int] = {
    "CY": 24, "GR": 23, "DE": 18, "GB": 18, "LT": 16, "EE": 16, "MT": 27, "RO": 20, "BG": 18,
    "PL": 24, "UA": 25, "GE": 18, "PK": 20, "IL": 19, "BE": 12, "NL": 14,
}


def _letters_to_digits(s: str) -> str:
    return "".join(str(int(c, 36)) for c in s)


def iban_check_digits(country: str, bban: str) -> str:
    """IBAN check digits (mod 97, ISO 7064)."""
    num = int(_letters_to_digits(bban + country + "00"))
    return f"{98 - num % 97:02d}"


def make_iban(country: str, bank_id: str, serial: int) -> str:
    """IBAN: country + check digits + bank code + number (padded with digits to the BBAN length)."""
    rest = BBAN_LEN[country] - len(bank_id)
    bban = bank_id + f"{serial:0{rest}d}"[-rest:]
    return country + iban_check_digits(country, bban) + bban


def iban_valid(iban: str) -> bool:
    s = iban[4:] + iban[:4]
    return int(_letters_to_digits(s)) % 97 == 1


# --- Names (Latin script) ------------------------------------------------------

# Facts ref.names.cy_first_names_male / _female / cy_surnames_top60 (medium, Forebears): by decreasing frequency.
FIRST_M = (
    "Andreas", "Georgios", "Costas", "Nicos", "Panayiotis", "Kyriacos", "Christos", "Charalambos", "Christakis",
    "Marios", "Ioannis", "Michalis", "Savvas", "Antonis", "Demetris", "Michael", "Stelios", "Michalakis",
    "Constantinos", "Petros", "Stavros", "Yiannakis", "Christodoulos", "Soteris", "George", "Panicos", "Pavlos",
    "Demetrios", "Loizos", "Theodoros", "Pantelis", "Nicolas", "Loucas", "Elias", "Costakis", "Neophytos",
    "Christoforos", "Spyros", "Yiannis", "Takis", "Vassos", "Giorgos", "Kypros", "Alexandros", "Antonios",
    "Charis", "Philippos", "Kyriakos", "Antonakis", "Iacovos", "Chrysostomos", "Eleftherios", "Evangelos",
    "Panagiotis", "Leonidas", "Lambros", "Demetrakis",
)
FIRST_F = (
    "Maria", "Eleni", "Anna", "Georgia", "Panayiota", "Androulla", "Christina", "Chrystalla", "Elena", "Maroulla",
    "Niki", "Stella", "Androula", "Katerina", "Irene", "Marina", "Despina", "Kyriaki", "Andri", "Demetra",
    "Ioanna", "Elli", "Maroula", "Anastasia", "Andriani", "Theodora", "Panagiota", "Anastassia", "Dora", "Despo",
    "Mary", "Angeliki", "Margarita", "Sophia", "Stavroulla", "Eleftheria", "Sofia", "Christiana", "Paraskevi",
    "Constantia", "Yiannoula", "Loukia", "Olga", "Stavroula", "Antonia", "Nitsa", "Xenia", "Katina", "Alexandra",
    "Athina", "Pantelitsa", "Myrofora", "Antigoni", "Andriana", "Evangelia", "Marianna", "Eftychia", "Kalliopi",
    "Koula", "Angela",
)
SURNAMES = (
    "Georgiou", "Charalambous", "Ioannou", "Constantinou", "Christodoulou", "Demetriou", "Michael", "Nicolaou",
    "Andreou", "Antoniou", "Kyriacou", "Savva", "Stylianou", "Christou", "Panayiotou", "Petrou", "Christoforou",
    "Christofi", "Vassiliou", "Theodorou", "Loizou", "Stavrou", "Neophytou", "Panayi", "Philippou", "Michaelides",
    "Pavlou", "Chrysostomou", "Alexandrou", "Kyprianou", "Louca", "Papadopoulos", "Panteli", "Elia",
    "Eleftheriou", "Georgiades", "Constantinides", "Spyrou", "Efstathiou", "Ioannides", "Demosthenous",
    "Anastassiou", "Chrysanthou", "Soteriou", "Gregoriou", "Savvides", "Socratous", "Achilleos", "Kyriakides",
    "Sophocleous", "Lambrou", "Evangelou", "Iacovou", "Costa", "Aristidou", "Papageorgiou", "Kyriakou",
    "Nicolaides", "Xenophontos", "Theocharous",
)
# Anchor frequencies (rank → number of bearers) from the notes of the same records; log-linear in between.
FIRST_M_ANCHORS = ((1, 51300), (2, 24900), (10, 8100), (57, 1200))
FIRST_F_ANCHORS = ((1, 34800), (2, 23800), (10, 5500), (60, 1200))
SURNAME_ANCHORS = ((1, 19300), (10, 10400), (30, 3400), (60, 1900))


def rank_weights(n: int, anchors: tuple[tuple[int, int], ...]) -> np.ndarray:
    """Weights by rank: log-linear interpolation of frequencies between anchor ranks."""
    r = np.arange(1, n + 1, dtype=float)
    xs = np.log([a for a, _ in anchors])
    ys = np.log([b for _, b in anchors])
    w = np.exp(np.interp(np.log(r), xs, ys))
    return w / w.sum()


W_FIRST_M = rank_weights(len(FIRST_M), FIRST_M_ANCHORS)
W_FIRST_F = rank_weights(len(FIRST_F), FIRST_F_ANCHORS)
W_SURNAMES = rank_weights(len(SURNAMES), SURNAME_ANCHORS)
FOREIGN_FIRST = (
    "James", "Oliver", "Thomas", "Daniel", "Anna", "Olga", "Irina", "Ivan", "Andrei", "Elena", "Mihai",
    "Ion", "Piotr", "Katarzyna", "Lukas", "Jonas", "Mark", "Sarah", "David", "Michael", "Ahmed", "Ali",
    "Bilal", "Giorgi", "Nino", "Sergiy", "Oksana", "Raj", "Peter", "Laura",
)
FOREIGN_LAST = (
    "Smith", "Brown", "Wilson", "Taylor", "Petrov", "Ivanova", "Popescu", "Ionescu", "Dimitrov",
    "Nowak", "Kowalski", "Schmidt", "Muller", "Weber", "Kazlauskas", "Tamm", "Cohen", "Levi", "Khan",
    "Hussain", "Beridze", "Kovalenko", "Shevchenko", "Walker", "Evans", "Hughes", "Fischer", "Novak",
)
COMPANY_A = (
    "Kyrenia", "Larnaca", "Limassol", "Paphos", "Nicosia", "Troodos", "Aphrodite", "Olive", "Cedar",
    "Blue Coast", "Mesogios", "Akamas", "Halloumi", "Carob", "Salt Lake", "Kition", "Amathus", "Marina",
    "Island", "Sunrise", "Pegasus", "Atlas", "Orion", "Delta", "Lefkara", "Commandaria", "Agros",
)
COMPANY_B = (
    "Supplies", "Trading", "Packaging", "Logistics", "Foods", "Construction", "Electrical", "Imports",
    "Services", "Consulting", "Hospitality", "Tours", "Rentals", "Engineering", "Wholesale", "Print",
    "Software", "Marine", "Bakery", "Motors", "Textiles", "Pharma", "Distributors", "Technical",
)
COMPANY_C = ("Ltd", "Ltd", "Ltd", "Limited", "Co Ltd", "LLC", "Enterprises Ltd", "Group Ltd")
FOREIGN_COMPANY = (
    "Global Capital Markets", "Apex Trade Partners", "Nordic Asset Group", "Prime FX Solutions",
    "Quantum Yield Holdings", "Bluechip Ventures", "Meridian Wealth", "Atlas Brokerage", "Vertex Digital",
    "Summit Invest Partners", "Euro Logistics Hub", "Baltic Supply Network", "Continental Parts",
)

# Facts ref.payees.cy_electricity, ref.payees.cy_water_local_gov, ref.payees.cy_water_nicosia (low), ref.payees.cy_telecoms.
UTILITIES = (
    "Electricity Authority of Cyprus", "Nicosia District Local Government Organisation", "Cyta",
    "Limassol District Local Government Organisation", "Epic", "PrimeTel PLC", "Cablenet Communication Systems PLC",
    "Larnaca District Local Government Organisation",
)
PHARMACIES = ("Pharmacy {s}", "{s} Pharmacy", "Pharmacy {s} & Co")
MERCHANT_ACQUIRERS = ("JCC Card Settlement", "Card Acquiring CY", "POS Settlement")


def person_names(rng: np.random.Generator, n: int, female: np.ndarray | None = None) -> list[str]:
    if female is None:
        female = rng.random(n) < 0.5
    fm = rng.choice(len(FIRST_M), n, p=W_FIRST_M)
    ff = rng.choice(len(FIRST_F), n, p=W_FIRST_F)
    sn = rng.choice(len(SURNAMES), n, p=W_SURNAMES)
    return [f"{FIRST_F[b] if f else FIRST_M[a]} {SURNAMES[c]}" for a, b, c, f in zip(fm, ff, sn, female)]


def foreign_names(rng: np.random.Generator, n: int) -> list[str]:
    a = rng.integers(0, len(FOREIGN_FIRST), n)
    b = rng.integers(0, len(FOREIGN_LAST), n)
    return [f"{FOREIGN_FIRST[i]} {FOREIGN_LAST[j]}" for i, j in zip(a, b)]


def company_names(rng: np.random.Generator, n: int) -> list[str]:
    a = rng.integers(0, len(COMPANY_A), n)
    b = rng.integers(0, len(COMPANY_B), n)
    c = rng.integers(0, len(COMPANY_C), n)
    return [f"{COMPANY_A[i]} {COMPANY_B[j]} {COMPANY_C[k]}" for i, j, k in zip(a, b, c)]


def foreign_company_names(rng: np.random.Generator, n: int) -> list[str]:
    a = rng.integers(0, len(FOREIGN_COMPANY), n)
    s = rng.choice(["Ltd", "OU", "UAB", "GmbH", "Sp. z o.o.", "LLC"], n)
    return [f"{FOREIGN_COMPANY[i]} {x}" for i, x in zip(a, s)]


def close_variant(name: str, rng: np.random.Generator) -> str:
    """A similar name for impersonation (VoP CLOSE_MATCH): Ltd ↔ Limited, a dropped word, a typo."""
    r = rng.random()
    if "Ltd" in name and r < 0.4:
        return name.replace("Ltd", "Limited")
    if r < 0.7 and len(name.split()) > 2:
        parts = name.split()
        return " ".join(parts[:-1])
    i = int(rng.integers(1, max(2, len(name) - 1)))
    return name[:i] + name[i + 1 :]
