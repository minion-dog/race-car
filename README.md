# Race Car: a toy car that learns the road by itself

Assignment 4 of Introduction to Software Engineering, Ariel University, fall 2026.

A small WiFi car with a camera drives laps on a printed road, with no hands on the keyboard. It has never seen the board before: it learns the road in one warm-up lap through its own camera, works out a fast path, and races for 60 seconds.

Best result of the real car so far: **about 9.4 laps in 60 seconds** on the long white board, with one departure from the road. Harder boards do not work well yet, see the table.

<div dir="rtl">

## איך זה עובד:

1. מוצאים בתמונה את הפסים של הקו המקווקו ואת הקווים הרציפים.
2. בהקפת החימום מחברים אותם לכביש אחד סגור.
3. מחשבים את הדרך עם זמן ההקפה הכי נמוך, לפי מה שהרכב באמת מסוגל לו.
4. בכל תמונה מחשבים איפה הרכב על הכביש, ושולחים לו היגוי וגז.

שום לוח לא שמור בתוכנה. מה שהרכב למד נשאר רק כל עוד התוכנה פתוחה.

ההסבר המלא: [`docs/DESIGN.md`](docs/DESIGN.md).

## איך מפעילים:

1. מדליקים את הרכב ושמים אותו על הכביש, כשהפסים מולו.
2. לחיצה כפולה על `race_car/Race Car 5.bat`. צריך Windows ו-Python 3. בפעם הראשונה הקובץ מתקין את מה שחסר, ולזה צריך אינטרנט.
3. בוחרים ב-Windows את ה-WiFi של הרכב.
4. לוחצים **G**. מכאן לא נוגעים במקלדת.

| מקש | מה הוא עושה |
|---|---|
| `G` | מתחילים: הקפת חימום, ואחריה מרוץ של 60 שניות |
| רווח | עצירה מיד |
| `N` | לוח אחר: שוכחים את הכביש |
| `A` | מהירות אוטומטית: הילוך אחד יותר אחרי כל הקפה נקייה |
| `1` עד `6` | הילוך קבוע |
| `T` | בדיקת סיבוב, צריך מטר על מטר פנוי |
| `Q` | יציאה |

ההקלטות נשמרות ב-`race_car/Drives`, לא עולות ל-git, והתוכנה לא קוראת אותן.

## תוצאות של הרכב האמיתי:

| גרסה | הלוח הלבן הארוך | לוח לבן 1 | הלוח הוורוד |
|---|---|---|---|
| Race Car 2, הילוך 1 | בערך 3.8 הקפות | יצא מהכביש | לא נוסה |
| Race Car 3, הילוך 3 | בערך 7.3 הקפות | יצא מהכביש | יצא מהכביש |
| Race Car 4, הילוך 3 | בערך 8.4 הקפות | יצא מהכביש | יצא מהכביש |
| Race Car 5, אוטומטי | בערך 9.4 הקפות, יציאה אחת. ההקפה הכי מהירה 5.77 שניות | בערך 5 הקפות, רחב מדי בפנייה החדה שמאלה | בערך 3.3 הקפות, יצא מהכביש |

ב-Race Car 5 ניסינו גם לוח ורוד שני: בערך הקפה אחת, ואז יצא מהכביש. כל המספרים הם ל-60 שניות, נסיעה אחת לכל תא, 25.12.2026.

כל תוצאה אחרת בפרויקט היא של סימולציה, ולא של הרכב.

## בדיקות:

לחיצה כפולה על `Run Tests.bat`. לא צריך רכב, ושום דבר לא נשלח לרכב. יש 63 בדיקות אוטומטיות. [ב-GitHub](https://github.com/minion-dog/race-car/actions/runs/51764314186) כולן רצו: 61 עברו ו-2 נכשלו. הפירוט: [`docs/TESTING.md`](docs/TESTING.md).

## מה עוד לא טוב:

- על לוחות עם פניות חדות הרכב טועה במקום שלו בכמה ס"מ, ואז הוא יוצא רחב.
- הוא נוסע אחורה יותר מדי. זה צריך לקרות רק אחרי שמשהו הוציא אותו מהכביש.
- אם מרימים אותו באמצע נסיעה, או מחליפים לוח בלי ללחוץ `N`, הוא לא תמיד מסתדר.
- הסימולטור קל מהמציאות.
- אם ה-WiFi מתנתק באמצע נסיעה, גם פקודת עצירה לא מגיעה לרכב. צריך לתפוס אותו ביד.

## מה יש בפרויקט:

| תיקייה | מה יש בה |
|---|---|
| `race_car/` | התוכנה, Race Car 5 |
| `sim/` | הסימולטור: לוחות מומצאים, מצלמה מצוירת, רכב מחושב |
| `tests/` | הבדיקות |
| `tools/` | דוח בדיקות, באגים שתולים, החלפת גרסה |
| `first_tools/` | הכלים הראשונים שבדקו את הרכב, המצלמה והפקודות |
| `docs/` | תכנון, בדיקות, שימוש ב-AI, ודוחות |

</div>

## History

Every version we saved is one commit and one tag, from `car-kit` through `race-app-1` … `race-app-21`, `line-car-1` … `line-car-3`, to `race-car-1` … `race-car-5`. They were put into git together on 25 December 2026; each commit message says when that version was really saved.

To see an old version on GitHub, pick its tag in the branch menu.

What happened before 25 December, what the commit dates get wrong and which tests we did then: [`docs/HISTORY.md`](docs/HISTORY.md) and [`docs/TESTING_HISTORY.md`](docs/TESTING_HISTORY.md). Versions 7.1, 9, 10, 12 and 19 of Race App were never saved in git; how to add them is written there.

Left out: recordings, logs, installer files, and the board maps of Race Car 1 (that version was dropped, because only the car's own camera is allowed, so it does not run from here). In the old files a first name and the WiFi number of the car were replaced; nothing else was changed.

## Credits

- Command format and addresses of the car: the course starter, [naomital/my-car-control](https://github.com/naomital/my-car-control).
- We read what other teams published about the car, without taking their code: [shiral2571-alt](https://github.com/shiral2571-alt/SoftwareEngineering_Ex4) (measurements of the same car) and `bnayaamitay` (camera numbers).
- Fonts in the old Race App versions: Inter and Roboto, with their licences beside them.
- The code, simulator, tests and documents were written by Claude (Anthropic) from our instructions, decisions and test drives: [`docs/AI_USAGE.md`](docs/AI_USAGE.md).
