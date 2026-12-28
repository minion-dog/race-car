"""Tests of the web version. SIMULATION: nothing here needs the car.

    python -m unittest discover -s web/tests

The page is JavaScript: node (nodejs.org) runs its parts here, and a browser without a window opens the whole page (Edge or Chrome).
Without node or without a browser these tests are skipped, and the report says so."""

import html
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEB = HERE.parent
ROOT = WEB.parent
sys.path[:0] = [str(ROOT / "sim"), str(ROOT / "tools")]

import car_model                                                    # noqa: E402

NODE = shutil.which("node") or next((q for q in (r"C:\Program Files\nodejs\node.exe",) if Path(q).exists()), None)
BROWSER = next((q for q in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                            r"C:\Program Files\Google\Chrome\Application\chrome.exe") if Path(q).exists()), None)


def in_node(code: str, given=None):
    """Runs JavaScript in node: C = car.js, B = boards.js, G = ghosts.js, given = what the test hands over. The code calls tell(answer)."""
    head = "const C=require(%s),B=require(%s),fs=require('fs'),G=fs.existsSync(%s)?require(%s):null;const given=JSON.parse(fs.readFileSync(0,'utf8'));const tell=q=>process.stdout.write(JSON.stringify(q));\n" % tuple(
        json.dumps(str(WEB / q)) for q in ("car.js", "boards.js", "ghosts.js", "ghosts.js"))
    done = subprocess.run([NODE, "-e", head + code], input=json.dumps(given), capture_output=True, text=True, encoding="utf-8", timeout=60)
    if done.returncode:
        raise AssertionError(done.stderr[-1500:])
    return json.loads(done.stdout)


def loaded(name: str):
    """Reads boards.js or ghosts.js without JavaScript."""
    text = (WEB / name).read_text(encoding="utf-8")
    return json.loads(re.search(r"all\.[A-Z]+ = (.*);\n", text).group(1))


@unittest.skipUnless(NODE, "node is not on this computer")
class TheCar(unittest.TestCase):
    """The car, the hands and the referee."""

    def test_tc_web_1_same_car(self):
        """TC-WEB-1: the car of the page drives like sim/car_model.py: 40 random drives of 6 s, less than a thousandth of a millimetre apart."""
        rng = random.Random(1)
        drives = []
        for _ in range(40):
            options = dict(x=rng.uniform(0, 100), y=rng.uniform(0, 100), th=rng.uniform(-3, 3), v=rng.choice((0.0, 40.0)), power=rng.uniform(0.84, 1.02), bend=rng.uniform(0.95, 1.05),
                           dead=rng.uniform(0.11, 0.145), dead_gas=rng.uniform(0.12, 0.17), grip=rng.uniform(205, 400), pull=rng.choice((0.0, 0.5, 1.0)), rub=rng.uniform(0.1, 1.2),
                           holds=(rng.uniform(0, 16), rng.uniform(0, 28)))
            commands = [(rng.randrange(256), rng.choice((0x80, 0x5C, rng.randrange(0x88, 0xC8), rng.randrange(256))), rng.choice((0.005, 0.02, 0.04, 0.1))) for _ in range(150)]
            drives.append(dict(options=options, commands=commands))
        theirs = in_node("tell(given.map(d=>{const s=C.fresh(d.options);return d.commands.map(c=>{C.step(s,c[0],c[1],c[2]);return [s.x,s.y,s.th,s.v]})}))", drives)
        far = 0.0
        for drive, there in zip(drives, theirs):
            state = car_model.new(**drive["options"])
            for command, q in zip(drive["commands"], there):
                state = car_model.step(state, *command)
                far = max(far, *(abs(state[name] - v) for name, v in zip(("x", "y", "th", "v"), q)))
        self.assertLess(far, 1e-4)

    def test_tc_web_2_hands(self):
        """TC-WEB-2: the wheel to the left turns the car to the left, evenly; the gears are faster one after the other; without a hand on it the car drives straight."""
        q = in_node("""
            const wheel=[]; for(let i=-20;i<=20;i++) wheel.push(C.steerByte(i/20));
            const turn=w=>{const s=C.fresh({...C.STUDENT,v:30}); for(let i=0;i<25;i++) C.step(s,C.steerByte(w),C.gasByte(30,1,0.93),0.02); return s.th};
            const speed=C.GEARS.map(g=>{const s=C.fresh({...C.STUDENT}); for(let i=0;i<200;i++) C.step(s,C.MIDDLE,C.gasByte(g.v,1,0.93),0.02); return s.v});
            const back=C.fresh({...C.STUDENT}); for(let i=0;i<50;i++) C.step(back,C.MIDDLE,C.gasByte(30,-1,0.93),0.02);
            tell({wheel,left:turn(1),half:turn(0.5),none:turn(0),right:turn(-1),speed,back:back.v})""")
        self.assertEqual(sorted(q["wheel"], reverse=True), q["wheel"])                       # 0 is the left stop of the car, 255 the right one
        self.assertEqual((q["wheel"][0], q["wheel"][-1]), (255, 0))
        self.assertGreater(q["left"], q["half"])
        self.assertGreater(q["half"], 0.15)
        self.assertLess(abs(q["none"]), 0.03)
        self.assertLess(q["right"], -0.3)
        self.assertEqual(sorted(q["speed"]), q["speed"])
        for want, got in zip((20, 30, 40, 55, 70), q["speed"]):
            self.assertAlmostEqual(got, want, delta=4)
        self.assertLess(q["back"], -15)

    def test_tc_web_3_referee(self):
        """TC-WEB-3: the page counts the laps of every ghost as the simulator counted them, and sees none of them leave the road."""
        q = in_node("""
            const out=[]; for(const raw of B){const b=C.unpack(raw); for(const g of G[raw.key]){
              const at=t=>C.middle(C.ghostAt(g,t)), r=new C.Referee(b,...at(0)); let outs=0;
              for(let i=1;i<=3000;i++){const p=at(i*0.02); if(r.look(p[0],p[1],i*0.02)==='out') outs++}
              out.push([raw.key,g.name,r.laps,g.laps,outs,r.quickest,g.best,C.ghostWay(g,60)/b.lap])}} tell(out)""")
        self.assertEqual(len(q), 3 * 7)
        for key, name, counted, laps, outs, quickest, best, way in q:
            with self.subTest(board=key, ghost=name):
                self.assertAlmostEqual(counted, laps, delta=0.03)
                self.assertAlmostEqual(way, laps, delta=0.02)
                self.assertAlmostEqual(quickest, best, delta=0.12)
                self.assertEqual(outs, 0)

    def test_tc_web_4_race(self):
        """TC-WEB-4: the clock starts with the first move, a race ends after 60 s, and nothing counts after that. Beside the road the page says so, and R puts the car back without a present of road."""
        q = in_node("""
            const b=C.unpack(B[0]), r=new C.Race(b), said=[];
            r.run(0.2,0,0,0); r.run(0.2,0,0,0); const waits=r.t;
            for(let i=0;i<150;i++) said.push(...r.run(0.02,0,1,5));             // straight on, at full speed: into the first bend and out of it
            const off={out:r.referee.out,outs:r.referee.outs,said:said.slice(),laps:r.referee.laps,at:r.t};
            r.back(); const back={gift:r.referee.way-(r.referee.good-r.referee.first)*b.step,out:r.referee.out,v:r.car.v,laps:r.referee.laps,way:r.referee.way/b.lap,side:Math.abs(r.referee.side)};
            for(let i=0;i<40;i++) r.run(0.02,0,0,0); const m=C.middle(r.car); r.referee.look(m[0],m[1],r.t); back.side=Math.abs(r.referee.side);
            for(let i=0;i<4000;i++) said.push(...r.run(0.02,0,0,0));
            const end={t:r.t,over:r.over,ends:said.filter(x=>x==='end').length,laps:r.referee.laps,x:r.car.x};
            for(let i=0;i<100;i++) said.push(...r.run(0.02,0,1,5));
            tell({waits,off,back,end,after:{laps:r.referee.laps,x:r.car.x,ends:said.filter(x=>x==='end').length}})""")
        self.assertEqual(q["waits"], 0)
        self.assertTrue(q["off"]["out"])
        self.assertEqual((q["off"]["outs"], q["off"]["said"]), (1, ["out"]))
        self.assertLess(q["off"]["laps"], 0.7)
        self.assertFalse(q["back"]["out"])
        self.assertEqual(q["back"]["v"], 0)
        self.assertLessEqual(q["back"]["way"], q["off"]["laps"])
        self.assertLess(abs(q["back"]["gift"]), 0.6)                # cm: it has driven as far as the place where it stands now
        self.assertLess(q["back"]["side"], 0.3)
        self.assertAlmostEqual(q["end"]["t"], 60, places=6)
        self.assertTrue(q["end"]["over"])
        self.assertEqual(q["end"]["ends"], 1)
        self.assertEqual((q["after"]["laps"], q["after"]["x"], q["after"]["ends"]), (q["end"]["laps"], q["end"]["x"], 1))

    def test_tc_web_5_no_present(self):
        """TC-WEB-5: who drives backwards over the line, or up and down, gets no lap."""
        q = in_node("""
            const b=C.unpack(B[0]), walk=places=>{const r=new C.Referee(b,...b.mid[0]); let at=0; for(const to of places){while(at!==to){at+=Math.sign(to-at); r.look(...b.mid[(at%b.n+b.n)%b.n],1)}} return r};
            tell({back:walk([-30]).laps, updown:walk([40,0,40,0,40,0,40]).laps*b.n, line:walk([5,-5,5,-5,5]).laps*b.n, lap:walk([b.n+1]).laps, times:walk([2*b.n+1]).times.length, n:b.n})""")
        self.assertEqual(q["back"], 0)
        self.assertAlmostEqual(q["updown"], 40, delta=0.6)
        self.assertAlmostEqual(q["line"], 5, delta=0.6)
        self.assertGreater(q["lap"], 1)
        self.assertEqual(q["times"], 2)

    def test_tc_web_11_network_gone(self):
        """TC-WEB-11: without a network the page and its files come from what the browser kept. A file that was never kept is missing: it is not answered with the page. What an older version kept is thrown away."""
        q = in_node("""
            const vm=require('vm'),kept=new Map(),on={},gone=[],home='https://a.test/race-car/';
            const cache={addAll:async all=>{for(const f of all) kept.set(new URL(f,home).href,f)},put:async()=>{}};
            const find=async(r,o)=>{const u=new URL(typeof r==='string'?r:r.url,home); if(o&&o.ignoreSearch) u.search=''; return kept.get(u.href)};
            const box={URL,Response:{error:()=>'missing'},location:new URL('sw.js',home),fetch:async()=>{throw new TypeError('no network')},
              caches:{open:async()=>cache,keys:async()=>['race-car-0','race-car-1','something else'],delete:async k=>{gone.push(k)},match:find},
              self:{addEventListener:(k,f)=>{on[k]=f},skipWaiting(){},clients:{claim(){}}}};
            vm.runInNewContext(fs.readFileSync(given,'utf8'),box);
            const ask=async(path,mode)=>{let a; on.fetch({request:{method:'GET',url:new URL(path,home).href,mode},respondWith:q=>{a=q},waitUntil(){}}); return a===undefined?'not ours':a};
            (async()=>{for(const k of ['install','activate']){let p; on[k]({waitUntil:q=>{p=q}}); await p}
              tell([await ask('./','navigate'),await ask('index.html?a=1','navigate'),await ask('scene.js','no-cors'),await ask('somewhere','navigate'),await ask('none.js','no-cors'),await ask('https://b.test/a.js','no-cors'),gone])})()""", str(WEB / "sw.js"))
        self.assertEqual(q, ["./", "index.html", "scene.js", "index.html", "missing", "not ours", ["race-car-0"]])


class TheFiles(unittest.TestCase):
    """What the page is made of."""

    def test_tc_web_6_no_lab_board(self):
        """TC-WEB-6: only boards that a computer made up. The file is what tools/make_web.py makes today, and no board of the lab is in it (rule R1)."""
        import make_web
        there = loaded("boards.js")
        self.assertEqual(there, json.loads(json.dumps(make_web.make_boards())))
        self.assertFalse({q[2] for q in make_web.BOARDS} & set(make_web.KEEP_OUT))
        import boards
        import numpy as np
        for name in boards.REAL:
            real = np.asarray(boards.real(name)["mid"])
            lap = np.hypot(*(np.roll(real, -1, 0) - real).T).sum()
            for q in there:
                mid = np.reshape(q["mid"], (-1, 2)) / make_web.UNIT
                self.assertGreater(abs(np.hypot(*(np.roll(mid, -1, 0) - mid).T).sum() - lap), 1.0, "%s is as long as %s" % (q["name"], name))

    def test_tc_web_7_nothing_from_outside(self):
        """TC-WEB-7: the page loads nothing from the internet and sends nothing, and every file that it names is there: it works without a network."""
        texts = {q.name: q.read_text(encoding="utf-8") for q in WEB.iterdir() if q.suffix in (".html", ".js", ".css", ".webmanifest")}
        for name, text in texts.items():
            with self.subTest(file=name):
                links = [q for q in re.findall(r"https?://[^\s\"'<>)]+", text) if not q.startswith(("http://www.w3.org/", "https://minion-dog.github.io/race-car", "https://github.com/minion-dog/race-car"))]
                self.assertEqual(links, [])
                self.assertIsNone(re.search(r"XMLHttpRequest|sendBeacon|WebSocket|document\.cookie", text))
        named = re.findall(r"(?:src|href)=\"([^\"#:]+)\"", texts["index.html"])
        named += [q["src"] for q in json.loads(texts["manifest.webmanifest"])["icons"]]
        kept = re.search(r"const FILES = \[(.*?)\]", texts["sw.js"], re.S).group(1)
        kept = [q for q in re.findall(r"\"([^\"]*)\"", kept) if q != "./"]
        for name in named + kept:
            with self.subTest(names=name):
                self.assertTrue((WEB / name).is_file(), name)
        needed = {q for q in named if not q.endswith("sw.js")} | {"index.html"}
        self.assertEqual(needed - set(kept), set(), "these are missing when there is no network")


@unittest.skipUnless(BROWSER, "no Edge or Chrome on this computer")
class ThePage(unittest.TestCase):
    """The whole page in a real browser without a window. It drives by itself when its address ends with ?test, and writes down what happened."""

    @classmethod
    def setUpClass(cls):
        """Opens the page once, as a file."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as there:
            done = subprocess.run([BROWSER, "--headless=new", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--no-first-run", "--user-data-dir=" + there, "--window-size=1280,720", "--virtual-time-budget=20000",
                                   "--dump-dom", (WEB / "index.html").as_uri() + "?test"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=110)
        told = re.search(r'<pre id="told"[^>]*>(.*?)</pre>', done.stdout, re.S)
        cls.q = json.loads(html.unescape(told.group(1))) if told else None
        cls.why = done.stdout[-300:] + done.stderr[-300:]

    def test_tc_web_8_whole_page(self):
        """TC-WEB-8: the page opens without a mistake, shows seven boards, paints a 3D picture and drives; after 60 s it shows the result of all four cars."""
        self.assertIsNotNone(self.q, "the page did not start: " + self.why)
        self.assertEqual(self.q["errors"], [])
        self.assertEqual(self.q["boards"], 7)
        self.assertTrue(self.q["drawn"], "the 3D picture is empty: %s colours" % self.q.get("kinds"))
        self.assertGreater(self.q["laps"], 0.02)
        self.assertEqual(self.q["word"], "SIMULATION")
        self.assertEqual((self.q["end"]["mode"], self.q["end"]["rows"], self.q["end"]["verdict"]), ("end", 4, "The bots win"))

    def test_tc_web_9_keys(self):
        """TC-WEB-9: every key does what the page says: arrows and WASD, 1 to 6, C, R and Escape."""
        q = self.q["keys"]
        self.assertGreater(q["go"]["v"], 20)
        self.assertEqual(q["go"]["gear"], 1)
        self.assertGreater(q["left"]["wheel"], 0.5)
        self.assertGreater(q["left"]["th"], q["go"]["th"] + 0.02)
        self.assertLess(q["right"]["wheel"], -0.5)
        self.assertLess(q["right"]["th"], q["left"]["th"])
        self.assertEqual(q["straight"]["wheel"], 0)
        self.assertLess(q["back"]["v"], -10)
        self.assertLess(abs(q["stop"]["v"]), 2)
        self.assertEqual(q["view"]["view"], "camera")
        self.assertTrue(q["off"]["out"] and q["off"]["warns"])
        self.assertFalse(q["again"]["out"] or q["again"]["warns"])
        self.assertEqual(q["home"]["mode"], "start")

    def test_tc_web_10_fingers(self):
        """TC-WEB-10: two thumbs on a phone: the left one steers by sliding, the right one drives while it holds, faster further up, back further down. A finger that is lifted lets go."""
        q = self.q["fingers"]
        self.assertGreater(q["go"]["v"], 25)
        self.assertEqual((q["go"]["way"], q["go"]["gear"]), (1, 2))
        self.assertGreater(q["left"]["wheel"], 0.3)
        self.assertLess(q["right"]["wheel"], -0.8)
        self.assertEqual((q["faster"]["way"], q["faster"]["gear"]), (1, 5))
        self.assertEqual(q["back"]["way"], -1)
        self.assertLess(q["back"]["v"], -8)                         # with the wheels at their stop the car is only half as fast
        self.assertEqual((q["off"]["way"], q["off"]["wheel"]), (0, 0))
        self.assertLess(abs(q["off"]["v"]), 2)

if __name__ == "__main__":
    unittest.main()
