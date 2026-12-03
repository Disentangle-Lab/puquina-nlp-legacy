"""Colonial-to-phonological orthographic normalizer for Puquina (ISO 639-3: puq).

Preserves the exact 1607 diplomatic transcription (`text_diplomatic`) from
Oré's *Rituale seu Manuale Peruanum* (e.g., `u/v`, `c/z/ç`, `h`, `y/i`, `qu`, `hu`)
while producing a deterministic phonologically normalized form (`text_normalized`)
grounded in Andean historical linguistics (Torero 2002; Adelaar & van de Kerke 2009).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class OrthographyRule:
    """Single ordered orthographic normalization rule with philological rationale."""

    name: str
    pattern: re.Pattern[str]
    replacement: str
    rationale: str


@dataclass(frozen=True, slots=True)
class NormalizationResult:
    """Dual representation preserving diplomatic text alongside phonological normalization."""

    text_diplomatic: str
    text_normalized: str
    applied_rules: tuple[str, ...] = field(default_factory=tuple)


# Ordered colonial Spanish -> phonological Puquina orthographic rules.
# Note: 'ch' is intentionally preserved as /tʃ/, 'ñ' as /ɲ/, 'll' as /ʎ/.
# Silent colonial 'h' before vowels (outside 'ch' and 'hu') is optionally
# handled via `strip_silent_h` because in Puquina word-initial 'h-' (e.g., 'hanigo')
# is frequently phonemic /h/ rather than silent Spanish orthography.
DEFAULT_COLONIAL_RULES: tuple[OrthographyRule, ...] = (
    # 1. Colonial 'hu' before vowel -> glide /w/ (e.g., huachunta -> wachunta)
    OrthographyRule(
        name="hu_to_w",
        pattern=re.compile(r"\bhu([aeiouáéíóú])"),
        replacement=r"w\1",
        rationale="Colonial Spanish digraph 'hu-' before vowels represents labiovelar glide /w/.",
    ),
    # 2. Colonial vocalic 'v' at word onset before consonant (e.g., vpalleno -> upalleno)
    OrthographyRule(
        name="initial_v_consonant_to_u",
        pattern=re.compile(r"\bv([bcdfghjklmnñpqrstvwxyz])"),
        replacement=r"u\1",
        rationale="1607 typography uses 'v' for word-initial vocalic /u/ before consonants.",
    ),
    # 3. Colonial 'qu' before e/i -> /k/ (e.g., yqui -> iki, quina -> kina)
    OrthographyRule(
        name="qu_front_to_k",
        pattern=re.compile(r"qu([ei])"),
        replacement=r"k\1",
        rationale="Colonial 'qu' before front vowels represents velar/uvular stop /k/.",
    ),
    # 4. Colonial cedilla 'ç' and 'z' -> sibilant /s/ (e.g., çapata -> sapata)
    OrthographyRule(
        name="cedilla_z_to_s",
        pattern=re.compile(r"[çz]"),
        replacement="s",
        rationale="Colonial 'ç' and 'z' map to sibilant /s/ in normalized Puquina orthography.",
    ),
    # 5. Colonial 'c' before front vowels e/i (not 'ch') -> /s/
    OrthographyRule(
        name="c_front_to_s",
        pattern=re.compile(r"c([ei])"),
        replacement=r"s\1",
        rationale="Colonial 'c' before e/i represents sibilant /s/.",
    ),
    # 6. Colonial 'c' elsewhere (except 'ch') -> /k/ (e.g., pacas -> pakas, capac -> kapak)
    OrthographyRule(
        name="c_non_ch_to_k",
        pattern=re.compile(r"c(?!h)"),
        replacement="k",
        rationale="Colonial 'c' before a/o/u or word-finally represents /k/.",
    ),
    # 7. Colonial vocalic 'y' word-initially before consonant or word-finally -> /i/
    OrthographyRule(
        name="vocalic_y_to_i",
        pattern=re.compile(r"(?:\by(?=[bcdfghjklmnñpqrstvwxz])|(?<=[bcdfghjklmnñpqrstvwxz])y\b)"),
        replacement="i",
        rationale="Colonial 'y' before consonants (e.g., 'yqui') or word-finally represents /i/.",
    ),
    # 8. Colonial 'gu' before e/i -> 'g' + e/i (velar stop)
    OrthographyRule(
        name="gu_front_to_g",
        pattern=re.compile(r"gu([ei])"),
        replacement=r"g\1",
        rationale="Colonial Spanish 'gu' before e/i encodes plain velar /g/.",
    ),
)

SILENT_H_RULE = OrthographyRule(
    name="strip_intervocalic_silent_h",
    pattern=re.compile(r"(?<=[aeiou])h(?=[aeiou])"),
    replacement="",
    rationale="Optional removal of non-phonemic intervocalic Spanish 'h'.",
)


class PuquinaOrthographyNormalizer:
    """Deterministic normalizer keeping diplomatic text intact while deriving phonological forms."""

    def __init__(
        self,
        rules: tuple[OrthographyRule, ...] = DEFAULT_COLONIAL_RULES,
        *,
        strip_intervocalic_h: bool = False,
    ) -> None:
        self._rules: tuple[OrthographyRule, ...] = (
            (*rules, SILENT_H_RULE) if strip_intervocalic_h else rules
        )

    @staticmethod
    def clean_diplomatic(text: str) -> str:
        """Normalize Unicode (NFC) and collapse extraneous whitespace without altering graphemes."""
        nfc = unicodedata.normalize("NFC", text)
        return re.sub(r"\s+", " ", nfc).strip()

    def normalize_word(self, word_diplomatic: str) -> NormalizationResult:
        """Normalize a single colonial Puquina word while preserving its diplomatic form."""
        diplomatic = self.clean_diplomatic(word_diplomatic)
        current = diplomatic.casefold()
        applied: list[str] = []

        for rule in self._rules:
            updated = rule.pattern.sub(rule.replacement, current)
            if updated != current:
                applied.append(rule.name)
                current = updated

        return NormalizationResult(
            text_diplomatic=diplomatic,
            text_normalized=current,
            applied_rules=tuple(applied),
        )

    def normalize_text(self, text_diplomatic: str) -> NormalizationResult:
        """Normalize a full colonial Puquina sentence/verse word by word."""
        diplomatic = self.clean_diplomatic(text_diplomatic)
        if not diplomatic:
            return NormalizationResult(text_diplomatic="", text_normalized="")

        normalized_tokens: list[str] = []
        applied_set: list[str] = []
        for raw_token in diplomatic.split(" "):
            res = self.normalize_word(raw_token)
            normalized_tokens.append(res.text_normalized)
            for rule_name in res.applied_rules:
                if rule_name not in applied_set:
                    applied_set.append(rule_name)

        return NormalizationResult(
            text_diplomatic=diplomatic,
            text_normalized=" ".join(normalized_tokens),
            applied_rules=tuple(applied_set),
        )
