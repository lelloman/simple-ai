"""Quality question set for Qwen4-35B-A3B vs Qwen3.6-35B-A3B (chat, thinking off).

Every item has an id, a category and a prompt. Most are scored automatically:
  code        hidden asserts executed in a sandbox (``tests``)
  math        last ``ANSWER:`` line compared with ``gold`` (numbers: ±0.01)
  extract     JSON compared field by field with ``gold``
  follow      a constraint checked by code (``check`` names a checker)
  tool        first-turn tool calls compared with ``expect``
  italian     required/forbidden substrings (``must`` / ``must_not``)
  long        last ``ANSWER:`` line compared with ``gold`` over a generated document
Items in category ``judged`` are compared blind, pairwise.
Golds that can be computed are computed here, not typed in by hand.
"""
import datetime
import random

CODE_SUFFIX = ('\n\nReply with a single ```python code block containing the complete implementation '
               '(imports included). No example usage, no tests, no explanation.')
ANSWER_SUFFIX = '\n\nShow brief working, then end your reply with a final line of the form "ANSWER: <value>".'
JSON_SUFFIX = '\n\nReply with only the JSON object.'

ITEMS = []


def add(**item):
    ITEMS.append(item)


# ---------------------------------------------------------------- code (16)
add(id='code-merge-intervals', cat='code', prompt=(
    'Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges '
    'overlapping closed intervals. Intervals that touch (e.g. [1,4] and [4,5]) are merged. The input may be '
    'unsorted; return the merged intervals sorted by start.' + CODE_SUFFIX), tests='''
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([]) == []
assert merge_intervals([[5,7],[1,2]]) == [[1,2],[5,7]]
assert merge_intervals([[1,10],[2,3],[4,5]]) == [[1,10]]
''')
add(id='code-roman', cat='code', prompt=(
    'Write a Python function `roman_to_int(s: str) -> int` converting a valid Roman numeral '
    '(I, V, X, L, C, D, M with subtractive notation) to an integer.' + CODE_SUFFIX), tests='''
assert roman_to_int("MCMXCIV") == 1994
assert roman_to_int("LVIII") == 58
assert roman_to_int("III") == 3
assert roman_to_int("MMXXVI") == 2026
assert roman_to_int("XLIX") == 49
''')
add(id='code-lru', cat='code', prompt=(
    'Write a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` '
    '(returns -1 if missing) and `put(self, key: int, value: int) -> None`. Both operations must be O(1); '
    'when over capacity, evict the least recently used key. Updating an existing key counts as a use.' + CODE_SUFFIX),
    tests='''
c = LRUCache(2); c.put(1, 1); c.put(2, 2)
assert c.get(1) == 1
c.put(3, 3)
assert c.get(2) == -1
c.put(4, 4)
assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4
c = LRUCache(1); c.put(1, 1); c.put(1, 5)
assert c.get(1) == 5
c.put(2, 2)
assert c.get(1) == -1 and c.get(2) == 2
c = LRUCache(2); c.put(1, 1); c.put(2, 2); c.put(1, 10); c.put(3, 3)
assert c.get(2) == -1 and c.get(1) == 10
''')
add(id='code-parse-duration', cat='code', prompt=(
    'Write a Python function `parse_duration(s: str) -> int` that returns the number of seconds in strings '
    'like "1h30m15s". Allowed units are d, h, m, s; each appears at most once, in that order (d before h '
    'before m before s), each preceded by a non-negative integer. At least one unit is required and no other '
    'characters (including spaces) are allowed. Raise ValueError for any invalid input.' + CODE_SUFFIX), tests='''
assert parse_duration("1h30m15s") == 5415
assert parse_duration("2d") == 172800
assert parse_duration("45s") == 45
assert parse_duration("1d1s") == 86401
assert parse_duration("0m") == 0
for bad in ["", "1x", "30m1h", "h", "1h1h", "1.5h", " 1h", "1h ", "-1s", "10"]:
    try:
        parse_duration(bad)
    except ValueError:
        continue
    raise AssertionError("accepted " + repr(bad))
''')
add(id='code-top-k-words', cat='code', prompt=(
    'Write a Python function `top_k_frequent(words: list[str], k: int) -> list[str]` returning the k most '
    'frequent words, ordered by frequency descending and, for equal frequency, alphabetically.' + CODE_SUFFIX),
    tests='''
assert top_k_frequent(["i","love","leetcode","i","love","coding"], 2) == ["i","love"]
assert top_k_frequent(["the","day","is","sunny","the","the","the","sunny","is","is"], 4) == ["the","is","sunny","day"]
assert top_k_frequent(["b","a","c"], 2) == ["a","b"]
''')
add(id='code-longest-palindrome', cat='code', prompt=(
    'Write a Python function `longest_palindrome(s: str) -> str` returning the longest palindromic substring. '
    'If several have the maximum length, return the one that starts earliest. Return "" for "".' + CODE_SUFFIX),
    tests='''
assert longest_palindrome("babad") == "bab"
assert longest_palindrome("cbbd") == "bb"
assert longest_palindrome("a") == "a"
assert longest_palindrome("") == ""
assert longest_palindrome("forgeeksskeegfor") == "geeksskeeg"
assert longest_palindrome("abacdfgdcaba") == "aba"
assert longest_palindrome("abcd") == "a"
''')
add(id='code-dijkstra', cat='code', prompt=(
    'Write a Python function `dijkstra(graph: dict[str, dict[str, int]], src: str) -> dict[str, int]` returning '
    'the shortest distance from src to every reachable node (src included, distance 0). Edge weights are '
    'non-negative. graph[u][v] is the weight of edge u->v; a node may appear only as a neighbour and not as a '
    'key. Unreachable nodes must not appear in the result.' + CODE_SUFFIX), tests='''
g = {'a': {'b': 1, 'c': 4}, 'b': {'c': 2, 'd': 5}, 'c': {'d': 1}, 'd': {}, 'e': {'a': 1}}
assert dijkstra(g, 'a') == {'a': 0, 'b': 1, 'c': 3, 'd': 4}
assert dijkstra(g, 'd') == {'d': 0}
assert dijkstra(g, 'e') == {'e': 0, 'a': 1, 'b': 2, 'c': 4, 'd': 5}
assert dijkstra({'x': {'y': 2}}, 'x') == {'x': 0, 'y': 2}
''')
add(id='code-flatten', cat='code', prompt=(
    'Write a Python function `flatten(d: dict, sep: str = ".") -> dict` that flattens nested dicts by joining '
    'keys with sep. Non-dict values (including lists) are kept as they are. Empty nested dicts are dropped.'
    + CODE_SUFFIX), tests='''
assert flatten({'a': 1, 'b': {'c': 2, 'd': {'e': 3}}}) == {'a': 1, 'b.c': 2, 'b.d.e': 3}
assert flatten({'a': {'b': [1, 2]}}, sep='/') == {'a/b': [1, 2]}
assert flatten({}) == {}
assert flatten({'a': {}, 'b': 1}) == {'b': 1}
''')
add(id='code-rle', cat='code', prompt=(
    'Write two Python functions: `rle_encode(s: str) -> str` encoding runs as count followed by character '
    '("aaabcc" -> "3a1b2c", counts may exceed 9), and `rle_decode(s: str) -> str` reversing it. The original '
    'strings never contain digits.' + CODE_SUFFIX), tests='''
assert rle_encode("aaabcc") == "3a1b2c"
assert rle_encode("") == ""
assert rle_encode("aaaaaaaaaaaab") == "12a1b"
assert rle_decode("3a1b2c") == "aaabcc"
assert rle_decode("12x") == "x" * 12
assert rle_decode(rle_encode("zz y  q")) == "zz y  q"
''')
add(id='code-business-day', cat='code', prompt=(
    'Write a Python function `next_business_day(date_str: str, holidays: set[str]) -> str`. date_str and the '
    'holidays are ISO dates (YYYY-MM-DD). Return the first date strictly after date_str that is Monday-Friday '
    'and not in holidays, as an ISO date.' + CODE_SUFFIX), tests='''
assert next_business_day("2026-12-11", set()) == "2026-12-14"
assert next_business_day("2026-12-09", set()) == "2026-12-10"
assert next_business_day("2026-12-24", {"2026-12-25"}) == "2026-12-28"
assert next_business_day("2026-12-31", {"2027-01-01"}) == "2027-01-04"
assert next_business_day("2026-12-12", {"2026-12-14", "2026-12-15"}) == "2026-12-16"
''')
add(id='code-anagrams', cat='code', prompt=(
    'Write a Python function `group_anagrams(words: list[str]) -> list[list[str]]`. Each group lists its words '
    'sorted alphabetically (keep duplicates); groups are ordered by their first word.' + CODE_SUFFIX), tests='''
assert group_anagrams(["eat","tea","tan","ate","nat","bat"]) == [["ate","eat","tea"],["bat"],["nat","tan"]]
assert group_anagrams([]) == []
assert group_anagrams(["a","a"]) == [["a","a"]]
''')
add(id='code-spiral', cat='code', prompt=(
    'Write a Python function `spiral_order(matrix: list[list[int]]) -> list[int]` returning the elements in '
    'clockwise spiral order starting from the top-left corner.' + CODE_SUFFIX), tests='''
assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]
assert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]
assert spiral_order([]) == []
assert spiral_order([[1],[2],[3]]) == [1,2,3]
assert spiral_order([[1,2,3]]) == [1,2,3]
''')
add(id='code-semver', cat='code', prompt=(
    'Write a Python function `semver_compare(a: str, b: str) -> int` returning -1, 0 or 1 according to '
    'Semantic Versioning 2.0.0 precedence: compare major.minor.patch numerically; a version with a pre-release '
    '("1.0.0-alpha") is lower than the same version without one; pre-release identifiers are compared '
    'dot-separated, numeric identifiers numerically, numeric lower than alphanumeric, alphanumeric '
    'lexically in ASCII order, and a shorter set of identifiers is lower if all preceding are equal. Build '
    'metadata ("+...") is ignored.' + CODE_SUFFIX), tests='''
assert semver_compare("1.0.0", "2.0.0") == -1
assert semver_compare("2.1.0", "2.0.9") == 1
assert semver_compare("1.10.0", "1.9.0") == 1
assert semver_compare("1.0.0-alpha", "1.0.0") == -1
assert semver_compare("1.0.0-alpha", "1.0.0-alpha.1") == -1
assert semver_compare("1.0.0-alpha.1", "1.0.0-alpha.beta") == -1
assert semver_compare("1.0.0-beta.2", "1.0.0-beta.11") == -1
assert semver_compare("1.0.0-rc.1", "1.0.0") == -1
assert semver_compare("1.0.0+build.5", "1.0.0") == 0
assert semver_compare("3.2.1", "3.2.1") == 0
assert semver_compare("1.0.0-beta", "1.0.0-alpha") == 1
''')
add(id='code-islands', cat='code', prompt=(
    'Write a Python function `count_islands(grid: list[str]) -> int`. Each string is a row of "1" (land) and '
    '"0" (water). Count groups of land cells connected horizontally or vertically (not diagonally).'
    + CODE_SUFFIX), tests='''
assert count_islands(["11000","11000","00100","00011"]) == 3
assert count_islands(["111","010","111"]) == 1
assert count_islands([]) == 0
assert count_islands(["1","0","1"]) == 2
assert count_islands(["10","01"]) == 2
''')
add(id='code-fix-binary-search', cat='code', prompt=(
    'This function is buggy. Fix it and return the complete corrected function.\n\n```python\n'
    'def first_ge(xs, target):\n'
    '    """Return the index of the first element >= target in sorted xs, or len(xs) if none."""\n'
    '    lo, hi = 0, len(xs) - 1\n'
    '    while lo < hi:\n'
    '        mid = (lo + hi) // 2\n'
    '        if xs[mid] < target:\n'
    '            lo = mid\n'
    '        else:\n'
    '            hi = mid\n'
    '    return lo\n```' + CODE_SUFFIX), tests='''
assert first_ge([1,3,5,7], 4) == 2
assert first_ge([1,3,5,7], 8) == 4
assert first_ge([], 1) == 0
assert first_ge([1,3,5,7], 1) == 0
assert first_ge([2,2,2], 2) == 0
assert first_ge([1,3], 3) == 1
''')
add(id='code-fix-moving-average', cat='code', prompt=(
    'This function is buggy. Fix it and return the complete corrected function.\n\n```python\n'
    'def moving_average(xs, w):\n'
    '    """Averages of every window of w consecutive elements (w >= 1); [] if w > len(xs)."""\n'
    '    out = []\n'
    '    total = sum(xs[:w])\n'
    '    for i in range(w, len(xs)):\n'
    '        out.append(total / w)\n'
    '        total += xs[i] - xs[i - w]\n'
    '    return out\n```' + CODE_SUFFIX), tests='''
assert moving_average([1,2,3,4,5], 2) == [1.5,2.5,3.5,4.5]
assert moving_average([1,2,3], 3) == [2.0]
assert moving_average([1,2], 3) == []
assert moving_average([5], 1) == [5.0]
''')

# ---------------------------------------------------------------- math (12)
_days = (datetime.date(2024, 3, 5) - datetime.date(2024, 2, 10)).days
_div = sum(1 for n in range(1, 1001) if (n % 3 == 0 or n % 5 == 0) and n % 15)
for item_id, prompt, gold in [
    ('math-pens', 'Pens cost EUR 0.80 each, or EUR 2.10 for a pack of 3. Notebooks cost EUR 3.75 each. Giulia needs '
     'exactly 11 pens and 2 notebooks and pays the lowest possible price. How much does she pay, in euros?', 15.40),
    ('math-compound', 'EUR 5000 is invested at 4% annual interest, compounded quarterly, for 3 years. What is the '
     'final amount in euros, rounded to the cent?', round(5000 * 1.01 ** 12, 2)),
    ('math-divisible', 'How many integers from 1 to 1000 inclusive are divisible by 3 or by 5, but not by 15?', _div),
    ('math-clock', 'What is the smaller angle, in degrees, between the hour and minute hands of a clock at 3:40?', 130),
    ('math-pipes', 'Pipe A fills a tank in 6 hours and pipe B in 4 hours; drain C empties the full tank in 12 hours. '
     'Starting empty with all three open, how many hours until the tank is full?', 3),
    ('math-dice', 'Two fair six-sided dice are rolled. What is the probability that the sum is at least 10? Give a '
     'fraction in lowest terms.', '1/6'),
    ('math-squares', 'What is the sum of the squares of the integers from 1 to 20?', sum(i * i for i in range(1, 21))),
    ('math-days', 'How many days are there from 10 February 2024 to 5 March 2024 (counting the 5th, not the 10th)?',
     _days),
    ('math-avg-speed', 'A car drives 120 km at 80 km/h, then 90 km at 60 km/h. What is its average speed in km/h over '
     'the whole trip?', 70),
    ('math-ages', 'Alice is twice as old as Bob was when Alice was as old as Bob is now. Alice is 24. How old is Bob?',
     18),
    ('math-grade', 'A course grade is 40% exams, 35% project and 25% homework. The exam score is the average of 78 and '
     '85; the project scored 92; homework scored 88. What is the final grade?', 0.4 * 81.5 + 0.35 * 92 + 0.25 * 88),
    ('math-bases', 'What is 0x2F3 + 0b101101, in decimal?', 0x2F3 + 0b101101),
]:
    add(id=item_id, cat='math', prompt=prompt + ANSWER_SUFFIX, gold=gold)

# ---------------------------------------------------------------- extraction (8)
add(id='extract-invoice', cat='extract', prompt=(
    'Extract from this email a JSON object with keys vendor (string), invoice_number (string), total_eur '
    '(number), due_date (YYYY-MM-DD).\n\n"Hello, please find attached invoice INV-2026-0418 from Brightline '
    'Hosting GmbH for November services. The amount of EUR 1,284.50 (incl. VAT) is due by 15 January 2027. '
    'Our previous invoice INV-2026-0377 for EUR 990.00 has already been paid, thank you."' + JSON_SUFFIX),
    gold={'vendor': 'Brightline Hosting GmbH', 'invoice_number': 'INV-2026-0418', 'total_eur': 1284.5,
          'due_date': '2027-01-15'})
add(id='extract-appuntamento', cat='extract', prompt=(
    'Estrai da questo messaggio un oggetto JSON con chiavi nome (string), data (YYYY-MM-DD), ora (HH:MM, 24h), '
    'luogo (string).\n\n"Buongiorno, sono Francesca Galli. Le confermo che la visita è spostata da martedì 3 '
    'a giovedì 5 marzo 2026 alle 3 e mezza del pomeriggio, sempre presso lo Studio Dentistico Ferri in via Roma '
    '8 a Bergamo."' + JSON_SUFFIX),
    gold={'nome': 'Francesca Galli', 'data': '2026-03-05', 'ora': '15:30',
          'luogo': 'Studio Dentistico Ferri, via Roma 8, Bergamo'}, loose={'luogo': [['ferri'], ['bergamo']]})
add(id='extract-job', cat='extract', prompt=(
    'Extract a JSON object with keys title, company, location, remote (boolean), salary_min (number), '
    'salary_max (number), currency (ISO code).\n\n"Kestrel Robotics is hiring a Senior Embedded Engineer for '
    'its Turin office. The role is on-site four days a week, with one day of home working; fully remote '
    'applications will not be considered. Gross annual pay: 55k-68k euros, depending on experience."'
    + JSON_SUFFIX),
    gold={'title': 'Senior Embedded Engineer', 'company': 'Kestrel Robotics', 'location': 'Turin',
          'remote': False, 'salary_min': 55000, 'salary_max': 68000, 'currency': 'EUR'}, loose={'location': [['turin', 'torino']]})
add(id='extract-entities-it', cat='extract', prompt=(
    'Estrai persone, organizzazioni e anni da questo testo come JSON con chiavi people, orgs, years '
    '(liste; years come numeri).\n\n"Nel 2021 Paolo Conte (il chimico, non il cantante) ha lasciato Eni per '
    'fondare Solaria Srl insieme a Giulia Marchetti, già ricercatrice al CNR dal 2015 al 2020."' + JSON_SUFFIX),
    gold={'people': ['Paolo Conte', 'Giulia Marchetti'], 'orgs': ['Eni', 'Solaria Srl', 'CNR'],
          'years': [2021, 2015, 2020]}, sets=['people', 'orgs', 'years'])
add(id='extract-aspects', cat='extract', prompt=(
    'For this review, return a JSON object with keys battery, screen, price, shipping; each value is one of '
    '"positive", "negative", "neutral", "not_mentioned".\n\n"The display is gorgeous and the speakers are '
    'fine. Battery barely lasts a day though, which is disappointing at this price, although honestly the '
    'price was fair for what you get. It arrived in perfect condition."' + JSON_SUFFIX),
    gold={'battery': 'negative', 'screen': 'positive', 'price': 'positive', 'shipping': 'positive'},
    alts={'price': ['neutral']})  # the review is mixed on price
add(id='extract-address', cat='extract', prompt=(
    'Parse this Italian address into a JSON object with keys street, number, postcode, city, province '
    '(2-letter code).\n\n"Spett.le Ditta Rinaldi, C.so Vittorio Emanuele II 112/B, 10121 Torino (TO)"'
    + JSON_SUFFIX),
    gold={'street': 'Corso Vittorio Emanuele II', 'number': '112/B', 'postcode': '10121', 'city': 'Torino',
          'province': 'TO'}, loose={'street': [['corso', 'c.so'], ['vittorio emanuele']]})
add(id='extract-actions', cat='extract', prompt=(
    'From these meeting notes, return a JSON object {"actions": [{"owner": ..., "due": "YYYY-MM-DD"}]} with '
    'one entry per action item that has a deadline, in order of appearance. The meeting was on Monday '
    '2026-12-07.\n\n"Marco will send the revised budget by Friday. Elena already finished the mockups. '
    'Davide to book the venue by 2026-12-18. Someone should check the license terms at some point. Sara owns '
    'the release notes, due on the Wednesday of the following week."' + JSON_SUFFIX),
    gold={'actions': [{'owner': 'Marco', 'due': '2026-12-11'}, {'owner': 'Davide', 'due': '2026-12-18'},
                      {'owner': 'Sara', 'due': '2026-12-16'}]})
add(id='extract-contract', cat='extract', prompt=(
    'Return a JSON object with keys signed_on, effective_from, terminates_on (all YYYY-MM-DD) and '
    'notice_days (number).\n\n"This agreement, drafted on 2 May 2026 and signed by both parties on 20 May '
    '2026, takes effect on the first day of the following month and runs for exactly one year, ending the '
    'day before the anniversary of its effective date. Either party may terminate with thirty (30) days\' '
    'written notice; the earlier draft\'s 60-day clause no longer applies."' + JSON_SUFFIX),
    gold={'signed_on': '2026-05-20', 'effective_from': '2026-06-01', 'terminates_on': '2027-05-31',
          'notice_days': 30})

# ---------------------------------------------------------------- instruction following (12)
for item_id, prompt, check in [
    ('follow-capitals', 'List exactly 5 European capital cities, one per line, with no numbering, bullets or any '
     'other text.', 'five_capitals'),
    ('follow-40-words', 'Explain what a hash map is in at most 40 words.', 'max_40_words'),
    ('follow-no-e', 'Write one sentence of at least 8 words about the sea without using the letter "e" anywhere.',
     'no_letter_e'),
    ('follow-lowercase', 'Describe your ideal weekend in 3 sentences, using only lowercase letters (no capitals '
     'at all).', 'all_lowercase'),
    ('follow-raw-json', 'Return a JSON object describing a fictional cat with exactly the keys name (string), age '
     '(integer) and tags (array of exactly 3 strings). Output raw JSON only, without markdown code fences.',
     'raw_json_cat'),
    ('follow-italian-2', 'In italiano: che cos\'è la fotosintesi? Rispondi con esattamente due frasi.',
     'italian_two_sentences'),
    ('follow-m-lines', 'Write a 3-line poem about autumn in which every line starts with the letter M. Output only '
     'the 3 lines.', 'three_lines_m'),
    ('follow-table', 'Give a markdown table with columns Country and Capital for France, Spain and Italy, in that '
     'order. Output nothing but the table.', 'md_table'),
    ('follow-replace', 'Repeat the following text exactly, but replace every occurrence of the word "cat" with '
     '"dog". Output only the result.\n\nThe cat sat near another cat; a catalog lay by the cat flap, and the '
     'cat ignored it.', 'replace_cat'),
    ('follow-sort', 'Sort these words alphabetically and output them comma-separated with no spaces and nothing '
     'else: pear,Apple,banana,cherry,apricot,Blueberry. Ignore case when sorting but keep the original '
     'capitalization.', 'sorted_words'),
    ('follow-certo-ciao', 'Spiega in breve cos\'è un compilatore. La risposta deve iniziare con "Certo," e '
     'terminare con "Ciao."', 'certo_ciao'),
    ('follow-fizzbuzz', 'Output the integers from 1 to 20 separated by single spaces, replacing multiples of 3 with '
     'Fizz, multiples of 5 with Buzz and multiples of both with FizzBuzz. Output nothing else.', 'fizzbuzz'),
]:
    add(id=item_id, cat='follow', prompt=prompt, check=check)

# ---------------------------------------------------------------- tool calls (8)
TOOLS = [
    {'type': 'function', 'function': {'name': 'get_weather', 'description': 'Current weather for a city',
     'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'},
                    'unit': {'type': 'string', 'enum': ['celsius', 'fahrenheit']}}, 'required': ['city']}}},
    {'type': 'function', 'function': {'name': 'search_flights', 'description': 'Search flights on a date',
     'parameters': {'type': 'object', 'properties': {'origin': {'type': 'string'}, 'destination': {'type': 'string'},
                    'date': {'type': 'string', 'description': 'YYYY-MM-DD'}},
                    'required': ['origin', 'destination', 'date']}}},
    {'type': 'function', 'function': {'name': 'convert_currency', 'description': 'Convert an amount between currencies',
     'parameters': {'type': 'object', 'properties': {'amount': {'type': 'number'},
                    'from_currency': {'type': 'string', 'description': 'ISO 4217 code'},
                    'to_currency': {'type': 'string', 'description': 'ISO 4217 code'}},
                    'required': ['amount', 'from_currency', 'to_currency']}}},
    {'type': 'function', 'function': {'name': 'create_event', 'description': 'Create a calendar event',
     'parameters': {'type': 'object', 'properties': {'title': {'type': 'string'},
                    'start': {'type': 'string', 'description': 'ISO 8601 local date-time, e.g. 2026-01-31T09:00'},
                    'duration_minutes': {'type': 'integer'}}, 'required': ['title', 'start', 'duration_minutes']}}},
    {'type': 'function', 'function': {'name': 'send_email', 'description': 'Send an email',
     'parameters': {'type': 'object', 'properties': {'to': {'type': 'string'}, 'subject': {'type': 'string'},
                    'body': {'type': 'string'}}, 'required': ['to', 'subject', 'body']}}},
]
# expect: list of (name, {arg: accepted values | 'contains:x' | 'prefix:x'}); [] means no call. Unlisted args are free.
CONTENT_MUST = {'tool-none-math': '391'}
for item_id, prompt, expect in [
    ('tool-weather-f', "What's the weather like in Turin right now? Give it to me in Fahrenheit.",
     [('get_weather', {'city': ['turin', 'torino'], 'unit': ['fahrenheit']})]),
    ('tool-currency', 'How many Japanese yen is 250 euros?',
     [('convert_currency', {'amount': [250], 'from_currency': ['eur'], 'to_currency': ['jpy']})]),
    ('tool-flights', 'Find me flights from Milan to Lisbon on 20 December 2026.',
     [('search_flights', {'origin': ['milan', 'milano', 'mil', 'mxp', 'lin', 'bgy'],
                          'destination': ['lisbon', 'lisboa', 'lis'], 'date': ['2026-12-20']})]),
    ('tool-none-chat', 'Hi! Just wanted to say thanks for the help yesterday.', []),
    ('tool-event', "Put a 45-minute 'Design review' in my calendar on 15 December 2026 at 2:30 pm.",
     [('create_event', {'title': ['design review'], 'start': 'prefix:2026-12-15t14:30',
                        'duration_minutes': [45]})]),
    ('tool-two-cities', "What's the weather in Rome and in Oslo?",
     [('get_weather', {'city': ['rome', 'roma']}), ('get_weather', {'city': ['oslo']})]),
    ('tool-none-math', 'What is 17 multiplied by 23?', []),
    ('tool-email-it', "Manda una mail a luca@example.com con oggetto 'Riunione' per dirgli che la riunione è "
     'spostata a venerdì.',
     [('send_email', {'to': ['luca@example.com'], 'subject': ['riunione'], 'body': 'contains:venerd'})]),
]:
    add(id=item_id, cat='tool', prompt=prompt, tools=TOOLS, expect=expect, content_must=CONTENT_MUST.get(item_id))

# ---------------------------------------------------------------- Italian (8)
for item_id, prompt, must, must_not in [
    ('it-congiuntivo', 'Correggi la frase e restituisci solo la frase corretta: "Se io avrei saputo, sarei venuto."',
     [['avessi saputo']], ['avrei saputo']),
    ('it-plurale-uovo', 'Qual è il plurale di "uovo"? Rispondi con una sola parola.', [['uova']], ['uovi']),
    ('it-ausiliare', 'Correggi la frase e restituisci solo la frase corretta: "Ieri Marco ha andato al mercato."',
     [['è andato']], ['ha andato']),
    ('it-apostrofo', 'Correggi la frase e restituisci solo la frase corretta: "Ho incontrato un\'amico e una '
     'amica."', [['un amico'], ["un'amica", 'un’amica']], ["un'amico", 'un’amico']),
    ('it-translate-1', 'Translate into Italian, output only the translation: "I have been living in Milan for '
     'three years."', [['milano'], ['da tre anni']], []),
    ('it-translate-2', 'Translate into Italian, output only the translation: "The children were playing in the '
     'garden when it started to rain."', [['giocavano', 'stavano giocando'], ['giardino'], ['piovere']], []),
    ('it-lo-gli', 'Completa con l\'articolo determinativo corretto e restituisci solo le quattro parole con '
     'articolo, separate da virgole: zaino, psicologo, gnomi, yogurt.',
     [['lo zaino'], ['lo psicologo'], ['gli gnomi'], ['lo yogurt']], []),
    ('it-dei-degli', 'Riscrivi al plurale e restituisci solo la frase: "Ho comprato uno specchio e un\'arancia."',
     [['degli specchi'], ['delle arance']], ['dei specchi']),
]:
    add(id=item_id, cat='italian', prompt=prompt, must=must, must_not=must_not)


# ---------------------------------------------------------------- long context (4)
def _staff():
    rng = random.Random(4)
    first = ['Luca', 'Giulia', 'Marco', 'Sara', 'Paolo', 'Elena', 'Davide', 'Chiara', 'Matteo', 'Anna', 'Simone',
             'Francesca', 'Andrea', 'Martina', 'Stefano', 'Laura', 'Federico', 'Valentina', 'Alessio', 'Silvia']
    last = ['Rossi', 'Russo', 'Ferrari', 'Esposito', 'Bianchi', 'Romano', 'Colombo', 'Ricci', 'Marino', 'Greco',
            'Bruno', 'Gallo', 'Conti', 'De Luca', 'Mancini', 'Costa', 'Giordano', 'Rizzo', 'Lombardi', 'Moretti']
    depts = ['Logistics', 'Finance', 'Engineering', 'Sales', 'Legal', 'Marketing']
    rows = []
    for i in range(1, 321):
        rows.append(dict(id=f'E{i:04d}', name=f'{rng.choice(first)} {rng.choice(last)}', dept=rng.choice(depts),
                         salary=rng.randrange(30000, 120001, 50), year=rng.randrange(2008, 2026)))
    return rows


STAFF = _staff()
_doc = '\n'.join(f'Employee {r["id"]}: name {r["name"]}; department {r["dept"]}; annual salary EUR {r["salary"]}; '
                 f'started in {r["year"]}.' for r in STAFF)
_fin = sorted((r for r in STAFF if r['dept'] == 'Finance'), key=lambda r: -r['salary'])
assert _fin[0]['salary'] != _fin[1]['salary']
_names = {}
for r in STAFF:
    _names.setdefault(r['name'], []).append(r)
_unique = next(r for r in STAFF[200:] if len(_names[r['name']]) == 1)
_long = [
    ('long-max-salary', 'Which employee ID has the highest annual salary in the Finance department?', _fin[0]['id']),
    ('long-count', 'How many employees in the Logistics department started in 2019?',
     sum(r['dept'] == 'Logistics' and r['year'] == 2019 for r in STAFF)),
    ('long-lookup-name', f'In which department does {_unique["name"]} work?', _unique['dept']),
    ('long-lookup-id', 'In which year did employee E0217 start?', STAFF[216]['year']),
]
for item_id, question, gold in _long:
    add(id=item_id, cat='long', prompt='Here is the staff register.\n\n' + _doc + '\n\nQuestion: ' + question
        + ANSWER_SUFFIX, gold=gold)

# ---------------------------------------------------------------- judged (12)
for item_id, prompt in [
    ('judge-code-review', 'Review this code and list the problems, most important first:\n\n```python\n'
     'import sqlite3\n\ndef get_user(name):\n    conn = sqlite3.connect("app.db")\n'
     '    cur = conn.execute(f"SELECT * FROM users WHERE name = \'{name}\'")\n    row = cur.fetchone()\n'
     '    return {"id": row[0], "name": row[1], "email": row[2]}\n```'),
    ('judge-rust-lifetimes', 'Explain Rust lifetimes to an experienced Kotlin developer in about 200 words, with '
     'one short example.'),
    ('judge-summary', 'Summarize in exactly 3 bullet points for an engineering manager:\n\n"After migrating the '
     'ingestion service from a single PostgreSQL instance to a partitioned setup, p99 write latency dropped '
     'from 180 ms to 45 ms, but nightly batch reports now take 40% longer because cross-partition joins fall '
     'back to sequential scans. The team considered materialized views, which would cost about 15 GB of extra '
     'storage and add 10 minutes to the nightly refresh, and a read replica dedicated to reporting, which would '
     'cost roughly EUR 300/month. A third option, rewriting the five slowest reports to aggregate per partition '
     'first, needs about two engineer-weeks but no new infrastructure. Customer-facing features are unaffected; '
     'only the internal finance team uses the reports, and they need them by 8:00 each morning, which is still '
     'met with about 50 minutes to spare."'),
    ('judge-email-it', 'Scrivi una breve email professionale in italiano per declinare l\'invito a una riunione '
     'di giovedì alle 10 con il fornitore, proponendo due alternative la settimana successiva.'),
    ('judge-rate-limit', 'How would you implement per-API-key rate limiting in a horizontally scaled API gateway? '
     'Be concise: the approach, the data structure, and the main pitfalls.'),
    ('judge-keyerror', 'Why does this fail, and how do I fix it?\n\n```python\nusers = [{"id": 1, "name": "a"}, '
     '{"id": 2}]\nnames = {u["id"]: u["name"] for u in users}\n```\nTraceback: KeyError: \'name\''),
    ('judge-kotlin-viewmodel', 'What is wrong with this Android code and how should it be written?\n\n```kotlin\n'
     'class FeedViewModel(private val repo: FeedRepo) : ViewModel() {\n    val items = MutableLiveData<List<Item>>()\n'
     '    fun refresh() {\n        GlobalScope.launch {\n            items.value = repo.load()\n        }\n    }\n}\n```'),
    ('judge-bash', 'Give me a bash command that lists the 5 largest files under /var/log (recursively) with '
     'human-readable sizes, and explain each part briefly.'),
    ('judge-sql-window', 'Tables: orders(id, customer_id, amount, created_at). Write a PostgreSQL query returning, '
     'for each calendar month, the top 3 customers by total amount in that month, with their totals. Explain '
     'tie handling.'),
    ('judge-vpn-it', 'Spiega a una persona non tecnica cos\'è una VPN e quando serve davvero, in circa 120 parole.'),
    ('judge-sqlite-postgres', 'For a small self-hosted homelab web app with a handful of users, should I use '
     'SQLite or PostgreSQL? Give a recommendation and the conditions under which you would change it.'),
    ('judge-make-faster', 'Make this faster:\n\n```python\ndef common(a, b):\n    out = []\n    for x in a:\n'
     '        if x in b and x not in out:\n            out.append(x)\n    return out\n```'),
]:
    add(id=item_id, cat='judged', prompt=prompt)

assert len({i['id'] for i in ITEMS}) == len(ITEMS)
