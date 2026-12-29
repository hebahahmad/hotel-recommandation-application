"""Content-based hotel recommendations using bag-of-words cosine similarity."""
from __future__ import annotations

import ast
import csv
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, TextIO


_COUNTRY_ALIASES = {
    "united kingdom": "United Kingdom", "uk": "United Kingdom",
    "great britain": "United Kingdom", "england": "United Kingdom",
    "the netherlands": "Netherlands", "netherlands": "Netherlands",
    "france": "France", "italy": "Italy", "spain": "Spain",
    "austria": "Austria", "belgium": "Belgium", "germany": "Germany",
    "portugal": "Portugal", "switzerland": "Switzerland",
}
_STOP_WORDS = {"a", "an", "and", "the", "for", "in", "of", "on", "to", "with", "is"}


@dataclass(frozen=True)
class Hotel:
    name: str
    address: str
    country: str
    tags: str
    rating: float


@dataclass(frozen=True)
class Recommendation:
    hotel: Hotel
    similarity: float


def normalize_country(country: str) -> str:
    cleaned = " ".join(country.split()).strip(" ,")
    return _COUNTRY_ALIASES.get(cleaned.casefold(), cleaned.title())


def country_from_address(address: str) -> str:
    normalized = " ".join(address.split()).rstrip(" ,")
    lower = normalized.casefold()
    for alias in sorted(_COUNTRY_ALIASES, key=len, reverse=True):
        if re.search(r"(?:^|[\s,])" + re.escape(alias) + r"$", lower):
            return _COUNTRY_ALIASES[alias]
    return ""


def parse_tags(value: str) -> str:
    """Accept plain text or the list-formatted tags used in the original dataset."""
    value = value.strip()
    if value.startswith("["):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, (list, tuple)):
                return " ".join(str(tag) for tag in parsed)
        except (ValueError, SyntaxError):
            pass
    return value


def load_hotels(source: TextIO) -> list[Hotel]:
    """Load and validate records from the documented CSV schema."""
    reader = csv.DictReader(source)
    required = {"Hotel_Name", "Hotel_Address", "Tags", "Average_Score"}
    if not required.issubset(reader.fieldnames or []):
        missing = ", ".join(sorted(required - set(reader.fieldnames or [])))
        raise ValueError(f"CSV is missing required columns: {missing}")

    hotels = []
    for row in reader:
        name = (row.get("Hotel_Name") or "").strip()
        address = (row.get("Hotel_Address") or "").strip()
        country = normalize_country(row.get("Country") or "") or country_from_address(address)
        try:
            rating = float(row.get("Average_Score") or "")
        except (ValueError, TypeError):
            continue
        if not name or not address or not country or not math.isfinite(rating) or not 0 <= rating <= 10:
            continue
        hotels.append(Hotel(name, address, country, parse_tags(row.get("Tags") or ""), rating))

    if not hotels:
        raise ValueError("No valid hotel records found. Check the country, address, and 0–10 ratings.")
    return hotels


def tokenize(text: str) -> Counter[str]:
    return Counter(word for word in re.findall(r"\b\w+\b", text.casefold()) if word not in _STOP_WORDS)


def cosine_similarity(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(count * right.get(word, 0) for word, count in left.items())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    return min(1.0, dot / (left_norm * right_norm))


def recommend(hotels: Iterable[Hotel], country: str, preferences: str = "", limit: int = 5) -> list[Recommendation]:
    """Filter by country, rank by preference similarity, then by guest rating."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    country = normalize_country(country)
    query = tokenize(preferences)
    best: dict[tuple[str, str], Recommendation] = {}
    for hotel in hotels:
        if normalize_country(hotel.country) != country:
            continue
        score = cosine_similarity(query, tokenize(hotel.tags))
        candidate = Recommendation(hotel, score)
        key = (hotel.name.casefold(), hotel.address.casefold())
        previous = best.get(key)
        if previous is None or (score, hotel.rating) > (previous.similarity, previous.hotel.rating):
            best[key] = candidate
    return sorted(best.values(), key=lambda item: (-item.similarity, -item.hotel.rating, item.hotel.name.casefold(), item.hotel.address.casefold()))[:limit]
