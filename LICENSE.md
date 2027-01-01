# AiSara licence

Required Notice: Copyright (c) 2026 DEEP WADI SDN. BHD.

The licensor is DEEP WADI SDN. BHD.

You may use this software under any one of the licences in section 1, or under one of the
additional permissions in section 2 and section 3. You select the one that fits your use.

## 1. PolyForm licences (texts unchanged)

- PolyForm Noncommercial License 1.0.0
  <https://polyformproject.org/licenses/noncommercial/1.0.0>
- PolyForm Free Trial License 1.0.0
  <https://polyformproject.org/licenses/free-trial/1.0.0>

## 2. Additional permission from the licensor: 90-day evaluation

This section is a separate permission from the licensor. It is not part of any PolyForm
licence.

Use to evaluate whether the software suits a particular application, for up to 90
consecutive calendar days, on behalf of you or your company, is also use for a permitted
purpose. All other terms of the PolyForm Free Trial License 1.0.0 apply to this
permission. This includes the rule that you may not distribute copies of the software.

## 3. Additional permission from the licensor: education

This section is a separate permission from the licensor. It is not part of any PolyForm
licence. It adds to the PolyForm Noncommercial License 1.0.0, which already permits use by
an educational institution and for personal study.

Use for education is also use for a permitted purpose. Education means teaching, learning,
course work, a thesis or academic research, by a student, a teacher, a school, a college, a
university or a training provider.

For this permission, it does not matter if the school, college, university or training
provider is public or private, if it is a company, if it makes a profit, or if the students
pay a fee. Its use for education is not commercial use.

All other terms of the PolyForm Noncommercial License 1.0.0 apply to this permission. You
may give copies of the software to the students of the course, together with this licence
and the Required Notice above.

This permission does not cover use in the operations of a business, or in a product or a
service other than the course. That use needs section 1, section 2 or section 4. This
includes a company that a university starts or owns. This paragraph does not reduce any
right that the PolyForm licences in section 1 give.

## 4. Other use

Any other use needs a paid licence from the licensor.
Contact: zaim@aisara.ai

## 5. What this licence covers

This section only explains the scope. It does not change the PolyForm texts.

"Software" means the AiSara source code and documentation of the licensor, and any version
made from them. This includes a version with changed names or a translation to another
programming language, by a person or by a machine.

The Software has these parts. The licence covers the code and the texts of each part:

| Part | File |
|---|---|
| Engine: tables, layers, weights of the known cases, limits | `krig.py` |
| Uncertainty for single rows | `doubt_fix.py` |
| Receipt and similar cases (explainable AI) | code cells of `AiSara-demo.ipynb` |
| Text: choice, yes/no and score | `aisara.py` |
| Search for the best settings, and synthetic rows | `best_settings.py` |
| Self-learning: throwing robot | `sim.py` and code cells of `AiSara-demo.ipynb` |
| Self-learning: Pong game | `game_pong.py` |
| Robot arm with broken joints | `robot_arm.py` |
| New robot arm that learns from zero | `new_arm.py` |
| Safety map of a drone | `drone_map.py` |
| The three notebooks: texts, code cells and figures | `AiSara-demo.ipynb`, `AiSara-tasks.ipynb`, `AiSara-text-demo.ipynb` |

The data tables of other owners keep their own licences. They are not part of the Software.

The licensor does not claim kriging, Gaussian processes or other public methods.

## 6. How a copy can be recognised

The design of AiSara leaves a pattern in its results. In a test with 24 estimates, a copy of
the code with changed names gave the same 24 numbers. The Gaussian process of scikit-learn
gave none of the 24 numbers to 6 digits. Equal digits are strong evidence of a copy. The
source code can also be compared.
