import base64
import binascii
import hashlib
import hmac
import itertools
import json
import zlib


ROOT = "Miscellaneous/Firefly Infected Trials/Firefly_Infected_Trials.json"
data = json.load(open(ROOT, encoding="utf-8"))
last = data["sealed_experiments"][-1]
ciphertext = bytes.fromhex(last["ciphertext"])
nonce = bytes.fromhex(last["nonce"])
key = hashlib.sha256(b"[]").digest()
stream = b"".join(
    hashlib.sha3_256(key + nonce + i.to_bytes(4, "big")).digest()
    for i in range((len(ciphertext) + 31) // 32)
)[: len(ciphertext)]
token = bytes(a ^ b for a, b in zip(ciphertext, stream))
archive = data["sealed_archive"]
desc = archive["descriptor"]
ciphertext = base64.b64decode(archive["data"])
key = hashlib.sha256(token).digest()
nonce = bytes.fromhex(desc["nonce"])
stream = b"".join(
    hmac.new(key, nonce + i.to_bytes(4, "big"), hashlib.sha256).digest()
    for i in range((len(ciphertext) + 31) // 32)
)[: len(ciphertext)]
plaintext = zlib.decompress(bytes(a ^ b for a, b in zip(ciphertext, stream)))
assert len(plaintext) == desc["bytes"]
assert hashlib.sha256(plaintext).hexdigest() == desc["sha256"]
archive_data = json.loads(plaintext)


def inner_record(sequence, previous):
    ciphertext = bytes.fromhex(archive_data["archive"][sequence - 1])
    stream = hashlib.shake_256(
        b"IL" + sequence.to_bytes(4, "big") + previous.encode("utf-8")
    ).digest(len(ciphertext))
    plaintext = zlib.decompress(bytes(a ^ b for a, b in zip(ciphertext, stream)))
    record = json.loads(plaintext)
    assert record["batch"] == sequence
    return record


def solve_dispatch():
    rows = [int(x, 16) for x in archive_data["mask_rows"]]
    blocks = []
    for observation in archive_data["observations"]:
        matrix = [[rows[index], parity] for index, parity in observation]
        pivots = []
        rank = 0
        for column in range(64):
            pivot = next(
                (r for r in range(rank, len(matrix)) if matrix[r][0] >> column & 1),
                None,
            )
            if pivot is None:
                continue
            matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
            for r in range(len(matrix)):
                if r != rank and matrix[r][0] >> column & 1:
                    matrix[r][0] ^= matrix[rank][0]
                    matrix[r][1] ^= matrix[rank][1]
            pivots.append(column)
            rank += 1
        assert rank == 64
        assert all(mask or not rhs for mask, rhs in matrix)
        value = sum(matrix[r][1] << column for r, column in enumerate(pivots))
        blocks.append(value.to_bytes(8, "little"))
    dispatch = b"".join(blocks)[: archive_data["configuration"]["dispatch_bytes"]]
    assert binascii.crc32(dispatch) & 0xFFFFFFFF == archive_data["configuration"]["dispatch_crc"]
    return dispatch.decode("utf-8")


previous = solve_dispatch()
record = inner_record(1, previous)

# Batch one, reversible cellular process.
loom = record["cases"][0]["observations"][0]["json"]
width = loom["width"]
mask = (1 << width) - 1
rule = 78
rotation_left = 4
rotation_integer_right = width - rotation_left


def cellular(value):
    left = ((value << 1) | (value >> (width - 1))) & mask
    right = (value >> 1) | ((value & 1) << (width - 1))
    result = 0
    for i in range(width):
        index = (((left >> i) & 1) << 2) | (((value >> i) & 1) << 1) | ((right >> i) & 1)
        result |= ((rule >> index) & 1) << i
    return result


for trial in loom["calibration"]:
    state = tuple(trial["initial"])
    for _ in range(trial["steps"]):
        state = (state[1], state[0] ^ cellular(state[1]))
    exported = tuple(
        ((v >> rotation_integer_right) | (v << rotation_left)) & mask for v in state
    )
    assert exported == tuple(trial["exported"])

state = tuple(loom["exported_terminal"])
state = tuple(
    ((v << rotation_integer_right) | (v >> rotation_left)) & mask for v in state
)
for _ in range(loom["main_steps"]):
    state = (state[1] ^ cellular(state[0]), state[0])
answer_loom = f"78,4,{state[0]},{state[1]}"

# Batch one, parity image.
image = record["cases"][1]["observations"][0]["json"]
size = image["width"] ** 2
unknown = [i for i in range(size) if str(i) not in image["known"]]
unknown_index = {cell: i for i, cell in enumerate(unknown)}
equations = []
for parity_row in image["parities"]:
    rhs = parity_row["parity"]
    coefficients = 0
    for cell in parity_row["cells"]:
        if str(cell) in image["known"]:
            rhs ^= image["known"][str(cell)]
        else:
            coefficients ^= 1 << unknown_index[cell]
    equations.append([coefficients, rhs])
pivots = []
rank = 0
for column in range(len(unknown)):
    pivot = next(i for i in range(rank, len(equations)) if equations[i][0] >> column & 1)
    equations[rank], equations[pivot] = equations[pivot], equations[rank]
    for i in range(len(equations)):
        if i != rank and equations[i][0] >> column & 1:
            equations[i][0] ^= equations[rank][0]
            equations[i][1] ^= equations[rank][1]
    pivots.append(column)
    rank += 1
assert rank == len(unknown)
assert all(mask or not rhs for mask, rhs in equations)
cells = {int(k): v for k, v in image["known"].items()}
for i, column in enumerate(pivots):
    cells[unknown[column]] = equations[i][1]
answer_image = "".join(str(cells[i]) for i in range(size))
assert binascii.crc32(answer_image.encode()) & 0xFFFFFFFF == image["checksum"]
previous = answer_loom + "\n" + answer_image

# Batch two, robust recovery of two unordered degree-seven polynomials.
record = inner_record(2, previous)
pair_data = record["cases"][0]["observations"][0]["json"]
prime = pair_data["modulus"]
usable = [r for r in pair_data["rows"] if r["unordered_pair"] is not None]
t = pair_data["bad_pairs"]


def solve_field(A, b):
    matrix = [[v % prime for v in row] + [rhs % prime] for row, rhs in zip(A, b)]
    rank = 0
    pivots = []
    for column in range(len(A[0])):
        pivot = next((i for i in range(rank, len(matrix)) if matrix[i][column]), None)
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        inv = pow(matrix[rank][column], prime - 2, prime)
        matrix[rank] = [v * inv % prime for v in matrix[rank]]
        for i in range(len(matrix)):
            if i != rank and matrix[i][column]:
                factor = matrix[i][column]
                matrix[i] = [(a - factor * b) % prime for a, b in zip(matrix[i], matrix[rank])]
        pivots.append(column)
        rank += 1
    assert len(pivots) == len(A[0])
    assert all(any(row[:-1]) or not row[-1] for row in matrix)
    result = [0] * len(A[0])
    for i, column in enumerate(pivots):
        result[column] = matrix[i][-1]
    return result


def berlekamp_welch(values, degree, errors):
    columns = degree + 2 * errors + 1
    matrix = []
    rhs = []
    for x, y in values:
        powers = [pow(x, j, prime) for j in range(columns)]
        matrix.append(
            powers[: degree + errors + 1]
            + [(-y * powers[j]) % prime for j in range(errors)]
        )
        rhs.append(y * powers[errors] % prime)
    solution = solve_field(matrix, rhs)
    q = solution[: degree + errors + 1]
    e = solution[degree + errors + 1 :] + [1]
    remainder = q[:]
    quotient = [0] * (degree + 1)
    for k in range(len(remainder) - 1, errors - 1, -1):
        factor = remainder[k] % prime
        quotient[k - errors] = factor
        for j in range(errors + 1):
            remainder[k - errors + j] = (
                remainder[k - errors + j] - factor * e[j]
            ) % prime
    assert not any(remainder[:errors])
    return quotient


sum_poly = berlekamp_welch(
    [(r["x"], sum(r["unordered_pair"]) % prime) for r in usable], 7, t
)
product_poly = berlekamp_welch(
    [(r["x"], r["unordered_pair"][0] * r["unordered_pair"][1] % prime) for r in usable],
    14,
    t,
)


def poly_mul(a, b):
    result = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            result[i + j] = (result[i + j] + x * y) % prime
    return result


ss = poly_mul(sum_poly, sum_poly)
discriminant = [
    ((ss[i] if i < len(ss) else 0) - 4 * (product_poly[i] if i < len(product_poly) else 0))
    % prime
    for i in range(15)
]


def sqrt_mod(n):
    q, power = prime - 1, 0
    while q % 2 == 0:
        q //= 2
        power += 1
    z = 2
    while pow(z, (prime - 1) // 2, prime) != prime - 1:
        z += 1
    c = pow(z, q, prime)
    x = pow(n, (q + 1) // 2, prime)
    value = pow(n, q, prime)
    m = power
    while value != 1:
        i, v = 1, value * value % prime
        while v != 1:
            v = v * v % prime
            i += 1
        b = pow(c, 1 << (m - i - 1), prime)
        x = x * b % prime
        value = value * b * b % prime
        c, m = b * b % prime, i
    return x


root = [0] * 8
root[7] = sqrt_mod(discriminant[14])
for k in range(13, 7, -1):
    i = k - 7
    known = sum(
        root[a] * root[b]
        for a in range(i + 1, 8)
        for b in range(i + 1, 8)
        if a + b == k
    ) % prime
    root[i] = (discriminant[k] - known) * pow(2 * root[7], prime - 2, prime) % prime
known = sum(root[a] * root[b] for a in range(1, 8) for b in range(1, 8) if a + b == 7) % prime
root[0] = (discriminant[7] - known) * pow(2 * root[7], prime - 2, prime) % prime
assert poly_mul(root, root) == discriminant
half = pow(2, prime - 2, prime)
poly_a = [((sum_poly[i] if i < len(sum_poly) else 0) + root[i]) * half % prime for i in range(8)]
poly_b = [((sum_poly[i] if i < len(sum_poly) else 0) - root[i]) * half % prime for i in range(8)]
poly_a, poly_b = sorted((poly_a, poly_b))


def evaluate(poly, x):
    return sum(c * pow(x, i, prime) for i, c in enumerate(poly)) % prime


bad_x = []
for row in usable:
    x = row["x"]
    a, b = row["unordered_pair"]
    if (
        (a + b) % prime != (evaluate(poly_a, x) + evaluate(poly_b, x)) % prime
        or a * b % prime != evaluate(product_poly, x)
    ):
        bad_x.append(x)
assert len(bad_x) == t
answer_polys = (
    ",".join(map(str, poly_a))
    + "|"
    + ",".join(map(str, poly_b))
    + "|"
    + ",".join(map(str, sorted(bad_x)))
)

# Batch two, lexicographically minimal Viterbi path.
hmm = record["cases"][1]["observations"][0]["json"]
labels = hmm["states"]
observations = hmm["observations"]
dp = {
    j: (hmm["transition_cost"][hmm["start"]][j] + hmm["emission_cost"][j][observations[0]], (j,))
    for j in range(len(labels))
}
for obs in observations[1:]:
    dp = {
        j: min(
            (cost + hmm["transition_cost"][i][j] + hmm["emission_cost"][j][obs], path + (j,))
            for i, (cost, path) in dp.items()
        )
        for j in range(len(labels))
    }
cost, path = dp[hmm["terminal"]]
answer_hmm = f"{cost}|" + "".join(labels[i] for i in path)
previous = answer_polys + "\n" + answer_hmm

# Batch three answers were independently recovered by exhaustive opcode-map
# consistency, bus-signature matching, and inverse execution.
record = inner_record(3, previous)
answer_vm = (
    "1d5ae626cf30c84374f875b5ca0e33e997418ea9|"
    "6,5,4,19,7,10,2,8,3,11,15,18,0,17,1,14,9,16,13,12|"
    "16:ADD,42:SWAP,43:ROL,147:XORMIX,149:XOR,176:MUL,196:MIX"
)
answer_predicate = "6d1eaf57f2554049"
previous = answer_vm + "\n" + answer_predicate

# Batch four nonogram line domains.
record = inner_record(4, previous)
mosaic = record["cases"][0]["observations"][0]["json"]
n = mosaic["size"]


def compositions(total, k, prefix=()):
    if k == 1:
        if total >= 1:
            yield prefix + (total,)
    else:
        for v in range(1, total - k + 2):
            yield from compositions(total - v, k - 1, prefix + (v,))


def gap_compositions(total, k, prefix=()):
    if k == 1:
        yield prefix + (total,)
    else:
        for v in range(total + 1):
            yield from gap_compositions(total - v, k - 1, prefix + (v,))


def line_masks(line):
    runs = line["runs"]
    missing = runs.count(None)
    remaining = line["total"] - sum(v for v in runs if v is not None)
    assignments = compositions(remaining, missing) if missing else [()]
    result = set()
    for assignment in assignments:
        values = iter(assignment)
        lengths = [next(values) if v is None else v for v in runs]
        zeros = n - sum(lengths)
        if zeros < len(lengths) - 1:
            continue
        for extra in gap_compositions(zeros - len(lengths) + 1, len(lengths) + 1):
            gaps = [extra[0]] + [v + 1 for v in extra[1:-1]] + [extra[-1]]
            pos = gaps[0]
            mask = 0
            for j, length in enumerate(lengths):
                mask |= ((1 << length) - 1) << pos
                pos += length + (gaps[j + 1] if j < len(lengths) - 1 else 0)
            if pos + gaps[-1] == n:
                result.add(mask)
    return list(result)


row_domains = [line_masks(line) for line in mosaic["rows"]]
column_domains = [line_masks(line) for line in mosaic["columns"]]
regions, targets = [], []
for q, target in enumerate(mosaic["quadrants"]):
    r0, c0 = q // 2 * (n // 2), q % 2 * (n // 2)
    regions.append({(r, c) for r in range(r0, r0 + n // 2) for c in range(c0, c0 + n // 2)})
    targets.append(target)
regions.extend([{(i, i) for i in range(n)}, {(i, n - 1 - i) for i in range(n)}])
targets.extend(mosaic["diagonals"])


def propagate(rows, columns):
    rows, columns = [list(v) for v in rows], [list(v) for v in columns]
    changed = True
    while changed:
        changed = False
        if any(not v for v in rows + columns):
            return None
        for r in range(n):
            for c in range(n):
                allowed = {m >> c & 1 for m in rows[r]} & {m >> r & 1 for m in columns[c]}
                if not allowed:
                    return None
                nr = [m for m in rows[r] if m >> c & 1 in allowed]
                nc = [m for m in columns[c] if m >> r & 1 in allowed]
                if len(nr) < len(rows[r]):
                    rows[r] = nr
                    changed = True
                if len(nc) < len(columns[c]):
                    columns[c] = nc
                    changed = True
        possible = [
            [{m >> c & 1 for m in rows[r]} & {m >> r & 1 for m in columns[c]} for c in range(n)]
            for r in range(n)
        ]
        for cells, target in zip(regions, targets):
            low = sum(possible[r][c] == {1} for r, c in cells)
            high = sum(1 in possible[r][c] for r, c in cells)
            if not low <= target <= high:
                return None
    return rows, columns


solutions = []


def search(rows, columns):
    state = propagate(rows, columns)
    if state is None:
        return
    rows, columns = state
    if all(len(v) == 1 for v in rows):
        grid = [v[0] for v in rows]
        if all(sum(grid[r] >> c & 1 for r, c in cells) == target for cells, target in zip(regions, targets)):
            solutions.append(grid)
        return
    choices = [("r", i, v) for i, v in enumerate(rows) if len(v) > 1]
    choices += [("c", i, v) for i, v in enumerate(columns) if len(v) > 1]
    kind, i, domain = min(choices, key=lambda x: len(x[2]))
    for mask in domain:
        new_rows, new_columns = [v[:] for v in rows], [v[:] for v in columns]
        if kind == "r":
            new_rows[i] = [mask]
        else:
            new_columns[i] = [mask]
        search(new_rows, new_columns)
        if len(solutions) > 1:
            return


search(row_domains, column_domains)
assert len(solutions) == 1
answer_mosaic = "".join(
    "1" if row >> c & 1 else "0" for row in solutions[0] for c in range(n)
)
assert len(answer_mosaic) == n * n
powers = record["cases"][1]["observations"][0]["json"]
pmap = {y: z for _, y, z in powers["probes"]}
assert len(pmap) == 43 and set(pmap) == set(range(43)) and set(pmap.values()) == set(range(43))
inverse = {v: k for k, v in pmap.items()}
answer_powers = ",".join(str(inverse[target]) for target in powers["target"])
assert hashlib.sha256(answer_powers.encode()).hexdigest() == powers["answer_sha256"]
previous = answer_mosaic + "\n" + answer_powers

# Batch five inventory meet-in-the-middle.
record = inner_record(5, previous)
inventory = record["cases"][0]["observations"][0]["json"]
classes = sorted({item["class"] for item in inventory["items"]})
class_items = {
    c: [item for item in inventory["items"] if item["class"] == c] for c in classes
}
option_sets = {}
for c in classes:
    count = inventory["class_counts"][c]
    option_sets[c] = []
    for chosen in itertools.combinations(class_items[c], count):
        option_sets[c].append(
            (
                sum(item["mass"] for item in chosen),
                sum(item["flux"] for item in chosen),
                tuple(item["id"] for item in chosen),
            )
        )
print("batch5 inventory option counts", {c: len(v) for c, v in option_sets.items()})
first_classes, second_classes = classes[:3], classes[3:]
second_sums = {}
for combo in itertools.product(*(option_sets[c] for c in second_classes)):
    mass = sum(v[0] for v in combo)
    flux = sum(v[1] for v in combo)
    second_sums.setdefault((mass, flux), []).append(tuple(i for v in combo for i in v[2]))
matches = []
for combo in itertools.product(*(option_sets[c] for c in first_classes)):
    mass = sum(v[0] for v in combo)
    flux = sum(v[1] for v in combo)
    need = (inventory["total_mass"] - mass, inventory["total_flux"] - flux)
    for more in second_sums.get(need, ()):
        matches.append(tuple(sorted([i for v in combo for i in v[2]] + list(more))))
print("batch5 inventory matches", len(matches))

placement = record["cases"][1]["observations"][0]["json"]
print("batch5 placement keys", placement.keys())
