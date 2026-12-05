"""
adapters/translation/translator.py
------------------------------------
Tradução local PT→EN usando Helsinki-NLP/Opus-MT.

Permite processar relatórios em português com modelos de NLP clínico
treinados em inglês. A tradução corre localmente (sem APIs externas),
mantendo o princípio de privacidade do sistema.
"""

from loguru import logger

_MODEL_NAME = "Helsinki-NLP/opus-mt-pt-en"
_translator = None
_tokenizer = None


def _load_translator():
    global _translator, _tokenizer
    if _translator is not None:
        return
    try:
        from transformers import MarianMTModel, MarianTokenizer
        logger.info(f"A carregar modelo de tradução: {_MODEL_NAME}")
        _tokenizer = MarianTokenizer.from_pretrained(_MODEL_NAME)
        _translator = MarianMTModel.from_pretrained(_MODEL_NAME)
        logger.info("Modelo de tradução PT→EN carregado ✓")
    except Exception as e:
        logger.error(f"Falha ao carregar tradutor: {e}")
        raise


class PortugueseTranslator:
    def translate(self, text: str) -> str:
        if not text.strip():
            return text
        _load_translator()
        lines = text.split("\n")
        translated_lines = []
        for line in lines:
            if not line.strip():
                translated_lines.append("")
                continue
            try:
                translated_lines.append(self._translate_line(line))
            except Exception as e:
                logger.warning(f"Falha ao traduzir linha, mantendo original: {e}")
                translated_lines.append(line)
        result = "\n".join(translated_lines)
        logger.info(f"Tradução PT→EN: {len(text)} → {len(result)} caracteres")
        return result

    def _translate_line(self, line: str) -> str:
        import torch
        inputs = _tokenizer([line], return_tensors="pt", padding=True,
                            truncation=True, max_length=512)
        with torch.no_grad():
            translated = _translator.generate(**inputs, max_length=512)
        return _tokenizer.decode(translated[0], skip_special_tokens=True)


_pt_translator = None

def get_translator() -> PortugueseTranslator:
    global _pt_translator
    if _pt_translator is None:
        _pt_translator = PortugueseTranslator()
    return _pt_translator


def detect_language(text: str) -> str:
    text_lower = text.lower()
    pt_markers = [" o ", " a ", " de ", " que ", " não ", " com ", " para ",
                  " uma ", " dos ", " está ", " são ", " ção", "ê", "ã", "õ", "ç"]
    en_markers = [" the ", " of ", " and ", " with ", " for ", " is ",
                  " are ", " was ", " patient ", " history "]
    pt_score = sum(text_lower.count(m) for m in pt_markers)
    en_score = sum(text_lower.count(m) for m in en_markers)
    return "pt" if pt_score > en_score else "en"
