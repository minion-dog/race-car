# ARCHITECTURE: the parts and how they work together

<div dir="rtl">

כאן כתוב **ממה** התוכנה בנויה ומי מדבר עם מי. למה בחרנו ככה: [`DESIGN.md`](DESIGN.md), חלק 8. מה היא חייבת לעשות: [`SRS.md`](SRS.md).

## 1. שלושה תהליכים:

התוכנה היא שלושה תהליכים של Windows. אם אחד עסוק, האחרים ממשיכים לעבוד.

| תהליך | הפונקציה ב-`race_car.py` | התפקיד |
|---|---|---|
| **חלון** | `main()` | מקשים, ציור, שעון המרוץ, הקלטה |
| **נהיגה** | `drive()` | תמונות מהרכב, החלטות, פקודות לרכב |
| **חישוב** | `think()` | ארבעה חישובים ארוכים: איך המצלמה מוטה, האם הרכב השלים הקפה, איך נראה כל הכביש, ומה הדרך המהירה עליו |

בתהליך הנהיגה יש שלושה חוטים (threads):

- **`Camera`** מקבל את הסרטון מהרכב ושומר רק את התמונה הכי חדשה.
- **החוט הראשי** מסתכל על כל תמונה חדשה, ושולח פקודה מיד אחריה.
- **`hands`** מקשיב לחלון. הוא שולח עוד פקודה כשתמונה לוקחת הרבה זמן, ועוצר את הרכב מיד כשמבקשים. אם החלון מת, הוא עוצר את הרכב בעצמו.

גם בתהליך החלון יש שני חוטי עזר. הם לא שולחים פקודות לרכב:

- **`Doctor`** בודק למה אין תמונה: האם המחשב ב-WiFi של הרכב, והאם המצלמה עונה.
- **`Wifi`** שואל את Windows כמה זמן המחשב מחובר ל-WiFi של הרכב. רק כשהרכב עומד, ולכל היותר פעם ב-5 שניות.

</div>

```mermaid
flowchart LR
    subgraph car["Car"]
        cam["Camera"]
        motor["Motor and steering"]
    end
    subgraph p2["Process 2: driving"]
        camera["Thread Camera, keeps the newest picture"]
        look["Main thread, looks at every picture"]
        hands["Thread hands, orders and extra commands"]
        brain["RaceDriver, race_driver.py"]
    end
    subgraph p1["Process 1: window"]
        main["main(), keys, drawing, recording"]
        doctor["Thread Doctor, why is there no picture"]
        wifi["Thread of wifi.py, how old is the WiFi connection"]
    end
    subgraph p3["Process 3: calculation"]
        serve["serve(), core.py"]
    end
    cam -->|"video, RTSP"| camera
    camera -->|"newest picture"| look
    look -->|"see(), act()"| brain
    hands -->|"act()"| brain
    look -->|"command, UDP"| motor
    hands -->|"command or stop, UDP"| motor
    brain -->|"question, Pipe"| serve
    serve -->|"answer, Pipe"| brain
    main -->|"orders, Pipe"| hands
    hands -->|"orders, queue"| look
    look -->|"pictures, shared memory"| main
    look -->|"facts, commands, error, ended: Queue"| main
    hands -->|"error, Queue"| main
    doctor -->|"text"| main
    windows["Windows, list of connections"] -->|"only read"| wifi
    wifi -->|"warning"| main
    main -.->|"stop, only when process 2 is gone"| motor
```

<div dir="rtl">

- **הזמנות מהחלון** (`orders`): `go`, `stop`, `gear`, `new`, `quit`. עם `go` באה עוד מילה: `learn` (המקש W), `race` (G) או `test` (T).
- **הודעות לחלון** (`notes`): `picture`, `log`, `error`, `ended`.
- **הדלת:** החלון תופס כתובת מקומית אחת במחשב, `127.0.0.1:47123`. תוכנה שנייה דופקת עליה, והראשונה עוצרת ונסגרת. ככה רק אחת מדברת עם הרכב.

## 2. מתמונה לפקודה:

</div>

```mermaid
sequenceDiagram
    participant Car as Car
    participant Cam as Thread Camera
    participant Main as Main thread of drive()
    participant Brain as RaceDriver
    participant Calc as Calculation process
    participant Win as Window process
    Car->>Cam: video
    Cam->>Main: newest picture
    Main->>Brain: see(picture, time of arrival, number)
    Brain->>Brain: beat.py says when it was taken
    Brain->>Brain: turned.py, moved.py, eyes.py, seen.py read the picture
    alt the place on the road is known
        Brain->>Brain: place.py says where the car is
        Brain->>Calc: ask() for the fastest path, once for every gear
        Calc-->>Brain: answer(), some pictures later
    else warm-up lap, or looking for the place
        Brain->>Brain: lane.py and survey.py learn the road
        Brain->>Calc: ask()
        Calc-->>Brain: answer(), some pictures later
    end
    Brain->>Brain: way.py or line.py gives the path, a note is kept for act()
    Main->>Brain: act(time)
    Brain-->>Main: steering, throttle, word for the screen
    Main->>Car: command, 16 bytes
    Main->>Win: picture, facts, commands sent
    Win->>Win: draws the window, writes the recording
```

<div dir="rtl">

- לפני W או G התוכנה קוראת ל-`wait()` במקום ל-`see()`: היא רק מחפשת פסים, ובודקת אם הכביש בהיר או כהה. אחרי W היא גם בודקת אם הזיזו את הרכב. הפקודה היא עצירה.
- `act()` לא מסתכל על תמונה. הוא קורא את הפתק האחרון ש-`see()` השאיר, ומחשב איפה הרכב יהיה כשהפקודה תגיע. לכן גם `hands` יכול לקרוא לו.
- פתק ישן: `act()` מאט בעדינות. פתק ישן מדי: הוא מחזיר גז כבוי. כשהרכב נמשך אחורה זה קורה הרבה יותר מוקדם.
- מ-Race Car 17 `act()` מסתכל לפני כל פקודה גם על הקווים, ומתקן את ההיגוי אם צריך: `guard()` במרוץ, `keeps()` ו-`rails()` בחימום. אם הרכב חייב לעצור ולהימשך אחורה מחליטה `rescue()`, פעם אחת בכל תמונה, בתוך `see()`. מ-Race Car 21 היא לא עוצרת רכב מהיר מדי, אלא רק מאטה אותו.
- עם קובץ ההפעלה לשני רכבים `see()` מחפש קודם את הרכב האחר (`other.py`), צובע אותו בצבע של הנייר, ורק אז קורא את התמונה. מה עושים איתו מחליט `rival.py`. בלי הקובץ הזה שני החלקים לא רצים.
- כל שאלה לתהליך החישוב מקבלת מספר. תשובה עם מספר אחר נזרקת.

## 3. איך המידע זורם בין הקבצים:

</div>

```mermaid
flowchart TD
    pic["Picture"] --> eyes["eyes.py<br/>dashes and solid lines"]
    pic --> turned["turned.py<br/>how far the car turned"]
    pic --> moved["moved.py<br/>how far the car drove"]
    pic -->|"number, time of arrival"| beat["beat.py<br/>when was it taken"]
    turned --> moved
    turned --> beat
    moved --> beat
    beat --> facts
    eyes --> seen["seen.py<br/>points on the solid lines"]
    eyes --> facts(["what this picture says"])
    seen --> facts
    turned --> facts
    moved --> facts
    eyes --> scan["scan.py<br/>map from above of the last half metre, warm-up"]
    scan --> lane
    pic -->|"two cars only"| other["other.py<br/>another car on our road"]
    other --> rival["rival.py<br/>stay behind it or pass it"]
    foresee["foresee.py<br/>what will it do next"] --> rival
    rival --> act
    facts -->|"warm-up"| lane["lane.py<br/>the road seen so far, and the car on it"]
    facts -->|"warm-up"| survey["survey.py<br/>everything seen in the lap, tilt of the camera"]
    facts -->|"race"| place["place.py<br/>where on the road is the car"]
    lane --> way["way.py<br/>way through the known piece"]
    lane --> survey
    survey -->|"tilt"| lane
    survey -->|"whole lap"| road["road.py<br/>one exact closed road"]
    road --> lane
    road --> place
    lane -->|"closed road"| line["line.py<br/>path with the lowest lap time"]
    way --> act["race_driver.py<br/>steering, throttle, gear"]
    line --> act
    place --> act
    act --> send["race_car.py<br/>command to the car"]
```

<div dir="rtl">

לתהליך החישוב `race_driver.py` שולח ארבע שאלות, דרך `core.py`:

| השאלה | הפונקציה | מה היא מפעילה |
|---|---|---|
| איך המצלמה מוטה היום | `how_it_sits()` | `survey.py` |
| האם הרכב חזר להתחלה | `come_round()` | `survey.py` |
| איך נראה כל הכביש | `whole_road()` | `survey.py`, `road.py`, והכנה בשביל `place.py`, לשני הכיוונים |
| מה הדרך המהירה על הכביש, להילוך אחד | `fastest()` | `line.py`, החיפוש הארוך |

כל השאר רץ בתהליך הנהיגה. אם תהליך החישוב לא נתן דרך מהירה, תהליך הנהיגה מחשב אותה בעצמו עם החיפוש הקצר, חתיכה קטנה בכל תמונה.

## 4. המצבים של נסיעה:

</div>

```mermaid
stateDiagram-v2
    [*] --> Waiting
    Waiting --> Drive : W or G
    Drive --> Stopped : MAP READY, time is over, SPACE, Q, X or error
    Stopped --> Waiting : recording saved
    Stopped --> [*] : Q or X

    state Drive {
        [*] --> OnRoad
        OnRoad --> HOLD : no picture fits
        HOLD --> OnRoad : a picture fits again
        HOLD --> NO_LINE : too far without a line
        OnRoad --> NO_LINE : no line at all
        NO_LINE --> OnRoad : line seen again
        OnRoad --> BACK : off the road, stuck, or it would cross a line
        BACK --> OnRoad : far enough back
        OnRoad --> WRONG_WAY : known road, turned round, proved twice
        WRONG_WAY --> OnRoad : somebody turned the car

        state OnRoad {
            [*] --> LEARN : new road
            [*] --> FIND : road known from before
            LEARN --> FIND : came round, road worked out
            FIND --> RACE : place is sure, path is ready
            FIND --> LEARN : no place found for 1 m
            RACE --> FIND : place is lost
            FIND --> READY : key W, path is ready
            READY --> STOPPING : next straight
            STOPPING --> MAP_READY : the car stands
        }
    }
```

<div dir="rtl">

- המילים הגדולות הן המילים שעל המסך. מתי בדיוק כל אחת מופיעה ומה הרכב עושה בה: [`DESIGN.md`](DESIGN.md), חלק 5.
- `Waiting`: הרכב עומד ועל המסך כתוב `READY`. `Stopped`: הרכב עומד וההקלטה נשמרת.
- אחרי W אין `RACE`. הרכב עובר דרך `READY`, `STOPPING` ו-`MAP READY`, ואז חוזר ל-`Waiting`. משם G מתחיל ישר ב-`RACE`, או ב-`FIND` אם הזיזו את הרכב.
- אחרי `HOLD`, `NO LINE` ו-`BACK` הרכב חוזר למצב שמתאים למה שהוא יודע עכשיו.
- רכב תקוע, שמקבל גז ולא זז, עובר ל-`BACK` גם מ-`HOLD` ומ-`NO LINE`.
- במצב `WRONG WAY` הגז כבוי. הרכב ממשיך כשסובבו אותו, או כשהתברר שהוא טעה.
- יש בכביש קטע שהרכב לא ראה: הוא נשאר ב-`LEARN` עד שראה גם אותו.
- לוח אחר בלי N: הרכב מתחיל ב-`FIND`. אחרי מטר בלי למצוא את המקום שלו הוא עובר ל-`LEARN`, והכביש החדש מחליף את הישן.
- במצב `NO LINE` הרכב זוחל, ואחרי כמה שניות הגז נכבה. הנסיעה עצמה נגמרת רק עם רווח או כשהזמן נגמר.

## 5. מי משתמש במי:

חץ = הקובץ הראשון עושה `import` לשני. אין חצים בכיוון ההפוך, ולכן אפשר לבדוק כל קובץ למטה לבד.

</div>

```mermaid
flowchart TD
    race_car["race_car.py"] --> race_driver["race_driver.py"]
    race_car --> core["core.py"]
    race_car --> wifi["wifi.py"]
    race_driver --> core
    race_driver --> beat["beat.py"]
    race_driver --> eyes["eyes.py"]
    race_driver --> seen["seen.py"]
    race_driver --> turned["turned.py"]
    race_driver --> way["way.py"]
    race_driver --> line["line.py"]
    race_driver --> moved["moved.py"]
    race_driver --> survey["survey.py"]
    race_driver --> road["road.py"]
    race_driver --> place["place.py"]
    race_driver --> lane["lane.py"]
    race_driver --> other["other.py"]
    race_driver --> rival["rival.py"]
    race_car -->|"new look only"| look["look.py"]
    look --> hud["hud.py"]
    look --> ui["ui.py"]
    hud --> hud_art["hud_art.py"]
    hud --> ui
    hud_art --> ui
    rival --> foresee["foresee.py"]
    rival --> line
    rival --> way
    lane --> scan["scan.py"]
    seen --> eyes
    moved --> lane
    survey --> lane
    road --> lane
    place --> lane
```

<div dir="rtl">

## 6. כל קובץ והתפקיד שלו:

כל הקבצים כאן הם ב-`race_car/`.

| קובץ | התפקיד | במה הוא משתמש |
|---|---|---|
| `race_car.py` | חלון, מקשים, מצלמה, קשר לרכב, הקלטה. מפעיל את שלושת התהליכים | `race_driver.py`, `core.py`, `wifi.py`, OpenCV, numpy. עם המראה החדש גם `look.py` |
| `race_driver.py` | הנהג: כמה היגוי, כמה גז, איזה הילוך ומה המצב. מחבר את כל שאר הקבצים | `core.py`, `beat.py`, `eyes.py`, `seen.py`, `turned.py`, `moved.py`, `lane.py`, `way.py`, `survey.py`, `road.py`, `line.py`, `place.py`, `other.py`, `rival.py`, OpenCV, numpy |
| `wifi.py` | קורא מהרשימה של Windows מתי המחשב התחבר ל-WiFi של הרכב, ומזהיר לפני מרוץ שהתמונות יכולות להיעצר בו | רק Python |
| `core.py` | מעביר חישוב ארוך לתהליך אחר ומביא את התשובה. חישוב של יותר מ-10 שניות נזרק. אם התהליך השני מת, החישוב נעשה כאן בחתיכות קטנות | רק Python |
| `beat.py` | אומר מתי כל תמונה צולמה, גם אם היא הגיעה באיחור או אחרי נתק | רק Python |
| `eyes.py` | מוצא בתמונה את הפסים ואת הקווים הרציפים | OpenCV, numpy |
| `seen.py` | בוחר נקודות על הקווים הרציפים | `eyes.py`, numpy |
| `turned.py` | מודד כמה הרכב הסתובב, לפי התזוזה של הקירות בתמונה: בכולה, ובשלושה חלקים שלה | OpenCV, numpy |
| `moved.py` | מודד כמה הרכב נסע, לפי התזוזה של הרצפה בתמונה | `lane.py`, OpenCV, numpy |
| `lane.py` | הקפת החימום: בונה את הכביש מהפסים ויודע איפה הרכב עליו. גם המספרים של הרכב ושל המצלמה כתובים שם | `scan.py`, OpenCV, numpy |
| `scan.py` | הקפת החימום: מפה מלמעלה של חצי המטר האחרון. אומר אם כביש שמנחשים מתאים למה שכבר ראינו | numpy |
| `way.py` | הקפת החימום: דרך טובה בקטע שכבר מכירים | numpy |
| `survey.py` | שומר כל מה שהרכב ראה בהקפה, מודד את ההטיה של המצלמה, ומגלה שהרכב חזר להתחלה | `lane.py`, OpenCV, numpy |
| `road.py` | עושה מכל זה כביש אחד מדויק וסגור, ואומר אם יש בו קטע שהרכב לא ראה | `lane.py`, numpy |
| `line.py` | המרוץ: מחשב את הדרך עם זמן ההקפה הקצר ביותר | numpy |
| `place.py` | המרוץ: שוקל הרבה מקומות אפשריים על הכביש ואומר איפה הרכב | `lane.py`, OpenCV, numpy |
| `other.py` | רק עם שני רכבים: מוצא בתמונה רכב אחר שעומד או נוסע על הכביש שלנו | OpenCV, numpy |
| `small.py` | רק עם קובץ ההפעלה לקונוסים ולאנשים: מוצא בתמונה דבר קטן או אדם שעומד על הכביש שלנו. נקרא מתוך `other.py` | `other.py`, OpenCV, numpy |
| `rival.py` | רק עם שני רכבים: איפה הרכב האחר, כמה מהר הוא, ומה עושים: נשארים מאחוריו או עוקפים | `foresee.py`, `line.py`, `way.py`, numpy |
| `foresee.py` | רק עם שני רכבים: מה הרכב שלפנינו יעשה בשתי השניות הבאות. רשת קטנה, והמספרים שלה ב-`foresee.npz` | numpy |
| `look.py` | רק עם המראה החדש: שם את המכשירים של הסימולטור על התמונה של הרכב | `hud.py`, `ui.py`, OpenCV, numpy |
| `hud.py`, `hud_art.py`, `ui.py` | המכשירים עצמם, איך הם מצוירים, והצבעים והאותיות | אחד את השני, OpenCV, numpy |

## 7. מה שמסביב לתוכנה:

התוכנה לא עושה `import` לשום דבר מכאן. החיצים הולכים רק לכיוון השני.

| תיקייה | התפקיד | במה היא משתמשת |
|---|---|---|
| `sim/` | עולם מצויר: `boards.py` ממציא לוחות, `real_look.py` ו-`view2.py` מציירים אותם, `car_model.py` הוא הרכב, `sim.py` מחבר הכל | `race_driver.py`, OpenCV, numpy |
| `tests/` | הבדיקות. `runs.py` ו-`simulations.py` מריצים נסיעות בסימולציה, `moments.py` ממציא רגעים בלי תמונות, `helpers.py` הוא רכב מזויף | `race_car/`, `sim/` |
| `tools/` | דוח בדיקות, באגים שתולים, והעתקה של גרסה חדשה | `tests/`, `race_car/` |
| `manual_car/` | נהיגה ביד: תוכנה נפרדת עם חלון משלה, ובה גם הבדיקות שלה. הנהג האוטומטי לא רץ שם | `race_car.py`, `lane.py`, `moved.py`, `turned.py`, OpenCV, numpy |
| `signs/` | תוספת: תמרורים. `sign_driver.py` יורש מ-`RaceDriver`, קורא את התמרורים (`signs.py`), מחליט מה עושים (`rules.py`), צובע אותם מחוץ לתמונה, ומוריד את המהירות שהנהג מתכנן. `race_with_signs.py` מפעיל את `race_car.py` עם הנהג הזה | `race_car/`, OpenCV, numpy |
| `qr_bridges/` | תוספת: תוכנה נפרדת בלי כביש. `finder.py` מוצא וקורא כרטיסים, `pilot.py` מחליט לאן נוסעים, `bridges.py` הוא החלון והקשר לרכב, `demo.py` הוא חדר מצויר במקום הרכב | `race_car.py`, `lane.py`, `turned.py`, OpenCV, numpy. החדר המצויר: גם `sim/car_model.py` |
| `dark/` | תוספת: `light_test.py` מחפש איזו פקודה מדליקה את האורות, קובץ אחד שלא צריך שום דבר אחר. `night.py` הוא העיניים ללילה, ו-`add_night.py` מוסיף אותן לעותק של תוכנת המרוץ | OpenCV, numpy |
| `hand_steering/` | תוספת: `hand_points.py` מוצא 21 נקודות בכל יד בתמונה של המחשב, עם שתי רשתות מוכנות מהתיקייה `models/`, `hand_eyes.py` אומר איזו יד היא איזו, `hand_stick.py` עושה מהן הגה והילוך, ו-`hand_car.py` נותן אותן ל-`manual_car.py` במקום המקשים | `manual_car/`, `race_car/`, OpenCV, numpy |
| `virtual_car/` | רכב שקיים רק במחשב ומדבר ברשת כמו הרכב האמיתי. `radio.py` הוא הרשת, `game.py` הרכבים והשופט, `car_view.py` ו-`toy.py` מה שהמצלמה רואה, `join.py` מפעיל תוכנה בלי לשנות אותה, ו-`virtual_car.py` הוא החלון. `phone_car.py` עם `phone_page/` הוא `manual_car` שמקבל טלפון במקום מקשים | `sim/`, OpenCV, numpy. לתמרורים, ל-QR וללילה גם `signs/`, `qr_bridges/` ו-`dark/`. לטלפון גם `manual_car/`, השרת הקטן של `phone/`, והאגודלים והמחוגים של `web/` |
| `web/` | דף לדפדפן, ב-JavaScript ובלי ספריות. `car.js` הוא הרכב, השופט והמרוץ, והוא לא מכיר את המסך. `scene.js` רק מצייר, ו-`app.js` מחבר ביניהם ומקבל את המקשים והאגודלים | כלום בזמן הנסיעה. את הלוחות והרוחות עושה `tools/make_web.py` מתוך `sim/` ומתוך כל גרסה |
| `menu/` | תוספת: `settings.py` הוא החלון עם המתגים. `race_with_extras.py` מרכיב נהג אחד מהתוספות שדולקות, ו-`pack.py` עושה מהכל תיקייה אחת. `direction.py` ו-`freeze.py` כותבים בחלון לאיזה כיוון נוסעים, ושהתמונה נעצרה | `race_car/`, `signs/`, `names/`, `dark/`, `overlay/`, OpenCV, numpy |
| `names/` | תוספת: `race_with_names.py` שולח לחלון מה הנהג רואה, ו-`names.py` מצייר קו ושם | `race_car/`, `signs/`, OpenCV, numpy |
| `overlay/` | תוספת: מצייר מעל התמונה את הדרך, הקירות והמחוגים. הוא מקבל מהנהג רק מידע, ולא מחליט כלום | `race_car/look.py`, OpenCV, numpy |
| `simulator/` | סימולטור תלת ממדי עם מפות, לנהיגה ולצפייה בנסיעות. ההסבר: [`RACE_SIMULATOR.md`](RACE_SIMULATOR.md) | `race_car/`, `sim/`, OpenGL, OpenCV, numpy |

**הרכב הווירטואלי, בזמן שהוא נוסע.** כל קופסה גדולה היא תהליך של Windows. תוכנה שנוהגת לא יודעת שהרכב לא אמיתי: היא מקבלת רק תמונות. רק השופט יודע איפה כל רכב נמצא:

</div>

```mermaid
flowchart LR
    subgraph window["virtual_car.py"]
        page["First page, board from above, results"]
    end
    subgraph play["game.py"]
        cars["Cars, crashes, referee"]
        net["radio.py, one address for every car"]
    end
    subgraph eye["car_view.py, one process for every car"]
        view["Draws what this car sees"]
    end
    subgraph drives["The program that drives, unchanged"]
        join["join.py, tells it the address"]
        prog["Race Car, Manual Car, Signs, QR Bridges or phone_car.py"]
    end
    phone["A phone: phone_page/ in its browser"]
    page -->|"orders, Pipe"| cars
    cars -->|"places and laps, Pipe"| page
    cars -->|"where every car is, Pipe"| view
    view -->|"picture, Pipe"| cars
    cars -->|"picture"| net
    net -->|"steering and throttle"| cars
    net -->|"video, RTSP"| prog
    prog -->|"commands, UDP"| net
    phone <-->|"only with phone_car.py, HTTP: thumbs one way, pictures and laps the other"| prog
    page -->|"starts it, sends W, G and stop"| join
    join --> prog
```

<div dir="rtl">

**הדף לטלפון, `phone/phone.py`,** כתוב ככה ש-`race_car.py` יטען אותו רק כשלוחצים P, והוא ירוץ בחוטים משלו בתוך תהליך החלון. **ב-`race_car.py` שכאן המקש P עוד לא קיים,** ולכן אין לו חץ בתרשימים למעלה. התרשים שלו והכללים: [`PHONE.md`](PHONE.md), חלק 3.

## 8. מה חלש בקוד:

הקוד של Race Car 22 עוד לא נקי, ומאז Race Car 13 הוא גדל. חלקים כל כך גדולים קשה להסביר וקשה לבדוק. לפני המרוץ לא משנים אותו רק בשביל הסדר: כל שינוי צריך שוב בדיקות ונסיעה. אחרי המרוץ זו הרשימה:

| מה | איפה | מה צריך לעשות |
|---|---|---|
| מחלקות גדולות מדי | `RaceDriver`: 1518 שורות, 88 פונקציות, 128 משתנים. ב-Race Car 13 היו 1253, 75 ו-112. `Lane`: 1372 שורות, 63 פונקציות. `Survey`: 784 שורות, 34 פונקציות. וחדשה, `Rival`: 764 שורות, 56 פונקציות | להוציא מ-`RaceDriver` חמש מחלקות: הטיית המצלמה, נסיעה אחורה, השמירה על הקווים, הילוכים, וחיפוש המקום |
| פונקציות ארוכות מדי | `race_car.py`: `main()` 165 שורות, `drive()` 150. `road.py`: `lay()` 170. `survey.py`: `step()` 133, `by_walk()` 118. `lane.py`: `follow_lines()` 125 | לחלק את `main()` לארבע: מקשים, הודעות מתהליך הנהיגה, ציור וסגירה. היום שורה אחת שם נותנת ערך ל-17 משתנים |
| שורות ארוכות מדי | 1823 שורות ארוכות מ-120 תווים, 429 מהן ב-`race_driver.py`, 283 ב-`lane.py` ו-255 ב-`rival.py` | הערות מעל השורה, לא אחריה |
| קוד שאף אחד לא משתמש בו | `way.py`: המחלקה `Race`, הפונקציה `own_line()`, והמספרים `GRIP_PRICE` ו-`LATE`. `race_driver.py`: `start_here()`, הפרמטרים `memory` ו-`planner`, וה-import של `DOWN_S`. `lane.py`: הפרמטר `gate`. `road.py`: ה-import של `HALF` | למחוק, ולהריץ את הבדיקות |
| קובץ אחד משנה קובץ אחר בזמן שהוא רץ | `race_driver.py` מחליף לרגע את `eyes.dashes`, ומשתמש ב-`eyes.CLOCKWISE` כמשתנה של לולאה. שגיאה באמצע יכולה להשאיר שם ערך לא נכון | להעביר את הפסים ואת הכיוון כפרמטרים |
| מספרי המצלמה בכמה מקומות | המספרים שמדדנו הם ב-`lane.py`: זום 290, גובה 3.38 ס"מ. ב-`eyes.py` וב-`seen.py` עוד כתוב 352 ו-3.2, כי שם משווים גדלים רק בערך. ב-`turned.py` כתוב 352, ו-`GAIN` מתקן אותו | מקום אחד לכולם |
| שם אחד עם שני ערכים | `rival.py`: `LOOKS` הוא 3, ושבע שורות אחר כך 0.70. `TC-COD-1` אדומה בגלל זה | שני שמות, ואז לבדוק שוב את התחזית: היא תלמד על רכב חדש רק אחרי שלושה מבטים |
| שמות של תוכנות ישנות שלנו | `Race Car 27.bat` עוצר גם את ה-Race App ואת תוכנות הבדיקה הישנות, כי שתי תוכנות ביחד נלחמות על הרכב. הן לא בפרויקט הזה. גם `race_car.py` מזכיר אותן | להוציא כשהן כבר לא על אף מחשב שלנו |

</div>
