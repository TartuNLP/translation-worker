import logging
import logging.config
import os
import unittest

from nmt_worker import Translator, read_model_config
from nmt_worker.prompts import build_incremental_prompt, build_prompt, prepare_references, prepare_terms, prompt_text
from nmt_worker.schemas import Response, Request, Reference, Term
from nmt_worker.copy_check import source_copy
from nmt_worker.script_check import cyrillic_output

REFERENCES = [Reference(source="Keegi ei tea, kus ma olen.", target="Niemand weiß, wo ich bin."),
              Reference(source="- Muidugi mitte, ma olen pime.", target="- Nein, ich bin blind."),
              Reference(source="Me ei pea sellised olema.", target="Wir müssen nie so sein.")]
TERMS = [Term(source="nõukogu", target="Rat"), Term(source="protokoll", target="Protokoll")]


class Prompts(unittest.TestCase):
    """
    Check that the configured prompts match the trainer's examples. Does not load the model.
    """
    config = read_model_config(os.environ.get('MODEL_CONFIG', 'config/config.yaml'))

    def test_prompt(self):
        prompt = prompt_text(build_prompt(self.config, "Ma ei muretse.", "Estonian", "German"))
        self.assertIn("<|user_start|>Translate from Estonian to German: Ma ei muretse.<|user_end|>", prompt)

    def test_reference_prompt(self):
        prompt = prompt_text(build_prompt(self.config, "Ma ei muretse, kus ma olen või kuidas ma sinna sattusin.",
                                          "Estonian", "German", prepare_references(REFERENCES)))
        self.assertIn(
            "<|user_start|>Translate from Estonian to German, using provided relevant reference examples. Reference "
            "examples: -Example 1 Estonian: Keegi ei tea, kus ma olen. German: Niemand weiß, wo ich bin. -Example 2 "
            "Estonian: - Muidugi mitte, ma olen pime. German: - Nein, ich bin blind. -Example 3 Estonian: Me ei pea "
            "sellised olema. German: Wir müssen nie so sein. Now translate Estonian text:\n\n"
            "Ma ei muretse, kus ma olen või kuidas ma sinna sattusin.<|user_end|>", prompt)

    def test_terminology_prompt(self):
        prompt = prompt_text(build_prompt(self.config, "Nõukogu kinnitas protokolli.", "Estonian", "German",
                                          terms=prepare_terms(TERMS)))
        self.assertIn(
            "<|user_start|>Translate from Estonian to German using the terminology list provided. Terminology list: "
            "nõukogu — Rat, protokoll — Protokoll. Now translate Estonian.: Nõukogu kinnitas protokolli.<|user_end|>",
            prompt)

    def test_incremental_prompt(self):
        prompt = prompt_text(build_incremental_prompt(self.config, "(2) Vabadusristi", "Estonian", "English", False))
        self.assertIn("<|user_start|>Translate incrementally from Estonian to English using simplified alignment. "
                      "<SPECIAL_177> Estonian: (2) Vabadusristi<|user_end|><|assistant_start|>", prompt)
        prompt = prompt_text(build_incremental_prompt(self.config, "(2) Vabadusristi aumärgil on kolm liiki:",
                                                      "Estonian", "English", True))
        self.assertIn("<SPECIAL_179> Estonian: (2) Vabadusristi aumärgil on kolm liiki:<|user_end|>", prompt)


class ScriptCheck(unittest.TestCase):
    """
    Check the Cyrillic output check for Latin-script targets. Does not load the model.
    """
    def test_cyrillic(self):
        self.assertTrue(cyrillic_output("В центре города протекает река Эмайыги, через которую перекинут Каарский мост."))
        self.assertTrue(cyrillic_output("Kaarsild — Каарский мост через реку Эмайыги."))  # mostly Cyrillic

    def test_latin(self):
        self.assertFalse(cyrillic_output("The Emajõgi river flows through the city centre."))
        self.assertFalse(cyrillic_output("Tolstoi kirjutas romaani „Война и мир“ aastatel 1863–1869."))
        self.assertFalse(cyrillic_output("2024–2025: 15 %"))
        self.assertFalse(cyrillic_output(""))

    def test_config(self):
        config = read_model_config(os.environ.get('MODEL_CONFIG', 'config/config.yaml'))
        self.assertIn('eng', config.latin_script_targets)
        self.assertNotIn('rus', config.latin_script_targets)


class CopyCheck(unittest.TestCase):
    """
    Check the detection of translations that only copy the source. Does not load the model.
    """
    SOURCE = "Eesti Vabariigi valitsus otsustas eile õhtul, et alates jaanuarist jõustub"

    def test_copy(self):
        self.assertTrue(source_copy(self.SOURCE, self.SOURCE))
        self.assertTrue(source_copy(self.SOURCE.upper() + ".", self.SOURCE))  # case and punctuation are ignored
        self.assertTrue(source_copy("Eesti Vabariigi  valitsus otsustas eile õhtul et alates jaanuarist jõustub",
                                    self.SOURCE))

    def test_translation(self):
        self.assertFalse(source_copy("The Government of the Republic of Estonia decided last night", self.SOURCE))
        self.assertFalse(source_copy("Eesti Vabariigi valitsus otsustas eile õhtul, et", self.SOURCE))  # part of it

    def test_short_source(self):
        # names, numbers and short phrases are often the same in both languages
        self.assertFalse(source_copy("Tartu Ülikool", "Tartu Ülikool"))
        self.assertFalse(source_copy("2024–2025: 15 %", "2024–2025: 15 %"))

    def test_config(self):
        config = read_model_config(os.environ.get('MODEL_CONFIG', 'config/config.yaml'))
        self.assertTrue(config.copy_guard)


class Apertus(unittest.TestCase):
    translator: Translator
    config = os.environ.get('MODEL_CONFIG', 'config/config.yaml')

    @classmethod
    def setUpClass(cls):
        model_config = read_model_config(cls.config)
        cls.translator = Translator(model_config)

    def test_text_translation(self):
        """
        Check that a response object is returned upon text translation request.
        """
        request = Request(text="Aga kuidagi peab hakkama saama.",
                          src="est",
                          tgt="eng")
        response = self.translator.process_request(request)
        self.assertIsInstance(response, Response)
        self.assertIsInstance(response.result, str)
        self.assertTrue(response.result.strip())

    def test_list_translation(self):
        """
        Check that lists are translated appropriately.
        """
        request = Request(text=["Tere!", "", "Magasin end välja ja olin eluga rahul."],
                          src="est",
                          tgt="eng")
        response = self.translator.process_request(request)
        self.assertIsInstance(response, Response)
        self.assertIsInstance(response.result, list)
        self.assertEqual(len(response.result), len(request.text))
        self.assertEqual(response.result[1], '')

    def test_structure(self):
        """
        Check that the sentence and paragraph structure of the input is kept.
        """
        request = Request(text="Täna on ilus ilm. Lähen jalutama.\n\nHomme sajab vihma.",
                          src="est",
                          tgt="eng")
        response = self.translator.process_request(request)
        paragraphs = response.result.split('\n\n')
        self.assertEqual(len(paragraphs), 2)
        self.assertTrue(all(paragraph.strip() for paragraph in paragraphs))

    def test_references(self):
        """
        Check that a request with reference translations is translated.
        """
        request = Request(text="Ma ei muretse, kus ma olen või kuidas ma sinna sattusin.",
                          src="est",
                          tgt="ger",
                          references=REFERENCES)
        response = self.translator.process_request(request)
        self.assertIsInstance(response.result, str)
        self.assertTrue(response.result.strip())

    def test_terminology(self):
        """
        Check that a request with a terminology list is translated with the given terms.
        """
        request = Request(text="Nõukogu kinnitas eelmise koosoleku protokolli.",
                          src="est",
                          tgt="ger",
                          terminology=TERMS)
        response = self.translator.process_request(request)
        self.assertIn("Rat", response.result)
        self.assertIn("Protokoll", response.result)

    def test_use_references_without_references(self):
        """
        Check that a request that asks for references without giving any is translated.
        """
        request = Request(text="Aga kuidagi peab hakkama saama.",
                          src="est",
                          tgt="eng",
                          use_references=True)
        response = self.translator.process_request(request)
        self.assertTrue(response.result.strip())

    def test_incremental(self):
        """
        Check that an incremental request is translated sentence by sentence, without the model's marker tokens.
        """
        for final in [False, True]:
            request = Request(text="Ma jõudsin koju. Kass oli juba", src="est", tgt="eng", incremental=True,
                              final=final)
            response = self.translator.process_request(request)
            self.assertEqual(response.status_code, 200)
            self.assertNotIn("SPECIAL", response.result)
            self.assertIn(". ", response.result)  # the complete first sentence keeps its period

    def test_no_source_copy(self):
        """
        Check that an unfinished incremental input is translated, not copied. With the apertus-v2 model and beam search,
        this input came back as a copy of itself before the copy guard.
        """
        text = ("Eesti Vabariigi valitsus otsustas eile õhtul toimunud erakorralisel istungil, et alates järgmise aasta "
                "jaanuarist jõustub")
        response = self.translator.process_request(Request(text=text, src="est", tgt="eng", incremental=True))
        self.assertEqual(response.status_code, 200)
        self.assertFalse(source_copy(response.result, text), response.result)

    def test_cyrillic_output(self):
        """
        Check that a request into a Latin-script language fails if a sentence is translated into Russian. The sentence
        is translated into Russian by the SuurTõlk checkpoint-11050 model only; with another model this test may fail.
        """
        request = Request(text=["Tere!", "Linna keskel on Emajõgi, selle üle viib Kaarsild."],
                          src="est",
                          tgt="eng")
        response = self.translator.process_request(request)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.status, "Internal translation error")
        self.assertIsNone(response.result)

    def test_cyrillic_beams_left_out(self):
        """
        Check that Cyrillic beams are left out before MBR for a Latin-script target. With the SuurTõlk checkpoint-11050
        model, MBR picks a Russian beam of this sentence (two near-identical Russian beams outvote the English ones).
        """
        request = Request(text="Aitäh, see on koik!", src="est", tgt="eng")
        response = self.translator.process_request(request)
        self.assertEqual(response.status_code, 200)
        self.assertFalse(cyrillic_output(response.result))


if __name__ == '__main__':
    logging.config.fileConfig('config/logging.debug.ini')
    unittest.main()
