import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from checker import textnorm as T
from checker.align import units
from checker.metrics import compare_words, words_of


def compare_texts(ref, hyp):
    return compare_words(words_of(ref), words_of(hyp))


def norm(text):
    return units(text.split())[0]


class TestNumbers(unittest.TestCase):
    PAIRS = [
        ("17", "seventeen"), ("17,", "Seventeen."), ("I am 17 years old", "I am seventeen years old"), ("0", "zero"), ("100", "a hundred"),
        ("105", "one hundred and five"), ("105", "a hundred and five"), ("105", "one hundred five"), ("123", "one hundred twenty three"),
        ("1,500", "one thousand five hundred"), ("1,500", "one thousand five hundred"), ("10,000", "ten thousand"), ("1,000,000", "one million"),
        ("21", "twenty-one"), ("21", "twenty one"), ("95", "ninety five"),
        ("1995", "nineteen ninety five"), ("1995", "nineteen ninety-five"), ("1900", "nineteen hundred"), ("1905", "nineteen oh five"),
        ("2005", "two thousand and five"), ("2005", "two thousand five"), ("2020", "twenty twenty"), ("2020", "two thousand and twenty"),
        ("2018", "two thousand and eighteen"), ("2000", "two thousand"),
        ("17th", "seventeenth"), ("21st", "twenty first"), ("2nd", "second"), ("3rd", "third"), ("12th", "twelfth"), ("40th", "fortieth"),
        ("100th", "one hundredth"), ("1st", "first"),
        ("3.5", "three point five"), ("3.14", "three point one four"), ("0.5", "zero point five"),
        ("50%", "fifty percent"), ("12.5%", "twelve point five percent"),
        ("\u00a35", "five pounds"), ("\u00a31", "one pound"), ("\u00a35.50", "five pounds fifty"), ("$20", "twenty dollars"), ("\u20ac3", "three euros"),
        ("\u00a31,500", "one thousand five hundred pounds"),
        ("the 1960s", "the nineteen sixties"), ("the 60s", "the sixties"), ("1960's", "nineteen sixties"), ("the '60s", "the sixties"),
        ("5pm", "five pm"), ("5:30", "five thirty"), ("10:05", "ten oh five"), ("5:30pm", "five thirty pm"),
        ("& more", "and more"),
    ]

    def test_written_and_spoken_forms_are_equal(self):
        for written, spoken in self.PAIRS:
            self.assertEqual(norm(written), norm(spoken), "%r and %r" % (written, spoken))

    def test_different_numbers_stay_different(self):
        for a, b in (("17", "seventeenth"), ("17", "70"), ("1995", "1996"), ("105", "150"), ("3.5", "35"), ("50%", "50"), ("\u00a35", "$5"),
                     ("2005", "2015"), ("17th", "18th"), ("1960s", "1970s"), ("1,500", "1,600")):
            self.assertNotEqual(norm(a), norm(b), "%r and %r" % (a, b))

    def test_identifiers_and_long_digit_strings_are_left_alone(self):
        self.assertEqual(norm("07700900123"), ["07700900123"])
        self.assertEqual(norm("007"), ["007"])
        self.assertEqual(norm("1234567890123"), ["1234567890123"])
        self.assertEqual(norm("b4"), ["b4"])

    def test_every_whole_number_up_to_twenty_thousand_gives_words(self):
        for n in range(0, 20001):
            words = T.normalise_word(str(n))
            self.assertTrue(words and all(w.isalpha() for w in words), n)

    def test_the_helpers_keep_their_old_results(self):
        self.assertEqual(T.number_to_words(0), "zero")
        self.assertEqual(T.number_to_words(123), "one hundred twenty three")
        self.assertEqual(T.number_to_words(999), "nine hundred ninety nine")
        self.assertEqual(T.cardinal_words(1500), "one thousand five hundred")
        self.assertEqual(T.cardinal_words(2000000), "two million")
        self.assertEqual(T.year_words(1995), "nineteen ninety five")

    def test_a_number_that_is_one_word_in_a_sentence_keeps_its_place_in_the_token_map(self):
        words, owner = units("in 1995 I was 17".split())
        self.assertEqual(words, ["in", "nineteen", "ninety", "five", "i", "was", "seventeen"])
        self.assertEqual(owner, [0, 1, 1, 1, 2, 3, 4])

    def test_collapsing_a_spoken_number_keeps_the_owners_valid_and_in_order(self):
        tokens = "it was two thousand and twenty one and a hundred and five people".split()
        words, owner = units(tokens)
        self.assertEqual(len(words), len(owner))
        self.assertEqual(owner, sorted(owner))
        self.assertTrue(all(0 <= o < len(tokens) for o in owner))
        self.assertEqual(words, ["it", "was", "twenty", "twenty", "one", "and", "one", "hundred", "five", "people"])


class TestSpelling(unittest.TestCase):
    PAIRS = [
        ("colour", "color"), ("colours", "colors"), ("coloured", "colored"), ("colourful", "colorful"), ("favourite", "favorite"), ("neighbours", "neighbors"),
        ("neighbourhood", "neighborhood"), ("behaviour", "behavior"), ("behavioural", "behavioral"), ("honour", "honor"), ("labour", "labor"),
        ("humour", "humor"), ("flavour", "flavor"), ("savoury", "savory"),
        ("realise", "realize"), ("realised", "realized"), ("recognised", "recognized"), ("organisation", "organization"), ("organisations", "organizations"),
        ("civilisation", "civilization"), ("apologise", "apologize"), ("emphasise", "emphasize"), ("summarise", "summarize"), ("prioritise", "prioritize"),
        ("analyse", "analyze"), ("analysed", "analyzed"), ("analysing", "analyzing"), ("paralysed", "paralyzed"),
        ("centre", "center"), ("centres", "centers"), ("centred", "centered"), ("theatre", "theater"), ("metre", "meter"), ("litre", "liter"),
        ("kilometre", "kilometer"), ("fibre", "fiber"), ("metre's", "meter's"),
        ("travelling", "traveling"), ("travelled", "traveled"), ("traveller", "traveler"), ("cancelled", "canceled"), ("labelled", "labeled"),
        ("modelling", "modeling"), ("counsellor", "counselor"), ("marvellous", "marvelous"), ("jewellery", "jewelry"), ("fulfil", "fulfill"),
        ("enrolment", "enrollment"), ("skilful", "skillful"),
        ("defence", "defense"), ("offence", "offense"), ("licence", "license"), ("practise", "practice"), ("practised", "practiced"),
        ("anaemia", "anemia"), ("paediatric", "pediatric"), ("oedema", "edema"), ("diarrhoea", "diarrhea"), ("haemorrhage", "hemorrhage"),
        ("foetus", "fetus"), ("leukaemia", "leukemia"), ("manoeuvre", "maneuver"),
        ("grey", "gray"), ("tyre", "tire"), ("kerb", "curb"), ("plough", "plow"), ("aluminium", "aluminum"), ("mum", "mom"), ("programme", "program"),
        ("pyjamas", "pajamas"), ("sceptical", "skeptical"), ("ageing", "aging"), ("judgement", "judgment"), ("moustache", "mustache"),
        ("mould", "mold"), ("catalogue", "catalog"), ("dialogue", "dialog"), ("enquiry", "inquiry"), ("aeroplane", "airplane"), ("yoghurt", "yogurt"),
        ("whilst", "while"), ("amongst", "among"), ("towards", "toward"), ("learnt", "learned"), ("spelt", "spelled"), ("burnt", "burned"),
        ("maths", "math"), ("nought", "zero"),
    ]

    def test_british_and_american_spellings_are_equal(self):
        for british, american in self.PAIRS:
            self.assertEqual(norm(british), norm(american), "%r and %r" % (british, american))

    def test_capitals_and_punctuation_do_not_matter_for_spelling(self):
        self.assertEqual(norm("Colour,"), norm("color"))
        self.assertEqual(norm("\u201cRealise.\u201d"), norm("realize"))

    def test_ordinary_words_are_not_changed(self):
        for word in ("four", "hour", "our", "your", "flour", "tour", "pour", "sour", "devour", "mother", "real", "reality", "color", "realize", "center",
                     "traveling", "mom", "label", "labeled", "final", "advertise", "exercise", "surprise", "promise", "revise", "supervise", "compromise",
                     "analysis", "dial", "level", "fuel", "rigorous", "glamour", "ounce", "pause", "program", "license", "practice", "defense", "jail", "tire",
                     "gray", "mold", "toward", "color", "center", "memory", "family", "people", "because", "really", "important", "centered"):
            self.assertEqual(norm(word), [word], word)

    def test_different_words_stay_different(self):
        for a, b in (("colour", "collar"), ("centre", "central"), ("realise", "real"), ("grey", "great"), ("licence", "silence"), ("mum", "mime")):
            self.assertNotEqual(norm(a), norm(b))

    def test_the_table_is_consistent(self):
        self.assertGreater(len(T.SPELLING), 1000)
        for british, american in T.SPELLING.items():
            self.assertNotEqual(british, american)
            self.assertNotIn(american, T.SPELLING, "chain: %s -> %s" % (british, american))
        for american in set(T.SPELLING.values()):
            if " " not in american:
                self.assertEqual(norm(american), [american])


class TestComparisons(unittest.TestCase):
    def test_equivalent_forms_are_not_errors(self):
        for a, b in (("I was 17 in 1995", "I was seventeen in nineteen ninety five"), ("the colour of the centre", "the color of the center"),
                     ("I realised it was the 17th", "I realized it was the seventeenth"), ("it cost \u00a35 or 50%", "it cost five pounds or fifty percent")):
            result = compare_texts(a, b)
            self.assertEqual((result["S"], result["D"], result["I"]), (0, 0, 0), (a, b))
            self.assertEqual(result["wer"], 0.0)

    def test_real_differences_are_still_errors(self):
        result = compare_texts("I was seventeen in nineteen ninety five", "I was eighteen in nineteen ninety six")
        self.assertEqual((result["S"], result["D"], result["I"]), (2, 0, 0))
        result = compare_texts("the colour of the sea", "the collar of the sea")
        self.assertEqual(result["S"], 1)


if __name__ == "__main__":
    unittest.main()
