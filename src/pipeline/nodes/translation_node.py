"""
pipeline/nodes/translation_node.py
-----------------------------------
Nó 0: Tradução PT→EN (opcional).

Corre no início do pipeline. Se o relatório estiver em português,
traduz para inglês para que os modelos de NLP clínico (EN) o processem.
O original é preservado em state.original_language_text.
"""

from loguru import logger
from src.domain.entities.pipeline import PipelineState
from src.adapters.translation.translator import get_translator, detect_language


def translation_node(state: PipelineState) -> PipelineState:
    lang = getattr(state, "source_language", None)
    if not lang:
        lang = detect_language(state.raw_text)
        logger.info(f"Idioma detetado: {lang}")

    if lang == "pt":
        logger.info("Nó 0: Tradução PT→EN")
        try:
            translator = get_translator()
            original = state.raw_text
            translated = translator.translate(original)
            state.original_language_text = original
            state.raw_text = translated
            state.was_translated = True
            logger.info("Tradução concluída — pipeline continua em EN")
        except Exception as e:
            logger.warning(f"Tradução falhou, processando texto original: {e}")
            state.was_translated = False
    else:
        state.was_translated = False

    return state
