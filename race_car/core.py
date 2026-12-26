"""The long calculation, on a processor core of its own: the car drives on meanwhile and no picture has to wait. (In small bits between the pictures, 1 s of calculating took 9 s.)

    c = Core(pipe, lens)       in the driving process. Without a pipe (tests, simulator) the same work is done at once in the same process. lens = the list of numbers that the work changes for itself
    c.ask(n, what, *facts)     begin with what(*facts), a function that yields after every bit of work; facts are copied, so the driving may go on changing its own
    c.answer()                 once for every picture: None = not yet. The answer is given after n pictures even if it was ready sooner: so every drive goes the same way, in the simulator too
    serve(pipe)                the other process: waits for work until the driving process is gone"""
import pickle
import time

WAIT_S = 12.0                                                                       # the other process does not answer for so long: it is dead, the work is done here
MOST_S = 10.0                                                                       # a road took 2.5 s on a busy laptop, and the car drives on meanwhile. What takes longer than this is given up
BIT_S = 0.020                                                                       # what must be done here gets so much time in every picture, the driving must not wait
TOO_LONG = "took too long"


class Core:
    def __init__(self, pipe=None, lens=()):
        self.pipe, self.job, self.left, self.out, self.t = pipe, 0, 0, None, 0.0
        self.alone, self.lens, self.bits, self.own, self.used = pipe is None, lens, None, None, 0.0      # the work that is done here: what is left of it, its own lens, the time it took
        self.busy, self.waits = False, False                                         # the other process has a question it has not answered yet; the newest question is not sent yet
        self.work, self.error = None, None                                          # what is being worked on (to do it here if the other process fails); the last mistake, for the log

    def ask(self, n, what, *facts):
        self.job, self.left, self.out, self.t = self.job + 1, n, None, time.perf_counter()
        self.drop()
        self.work = pickle.dumps((what, facts), pickle.HIGHEST_PROTOCOL)
        self.waits = self.pipe is not None
        self.send()
        if self.alone:
            self.out = done(self.work)

    def send(self):
        """The newest question goes out only when the other process listens. While it still works on an older one (a drive that was stopped), or holds out that answer, both would wait for each other for ever"""
        if self.pipe is None or not self.waits:
            return
        try:
            while self.busy and self.pipe.poll():
                self.pipe.recv()
                self.busy = False
            if not self.busy:
                self.pipe.send_bytes(self.job.to_bytes(4, "big") + self.work)
                self.busy, self.waits, self.t = True, False, time.perf_counter()
        except (EOFError, OSError, ValueError):
            self.pipe = None

    def answer(self):
        self.left -= 1
        self.send()
        if self.out is None and self.pipe is not None:
            try:
                while self.out is None and not self.waits and self.pipe.poll():
                    job, out = self.pipe.recv()
                    self.busy = False
                    self.out = out if job == self.job else None                     # an answer to an older question is thrown away
            except (EOFError, OSError):
                self.pipe = None
            if self.out is None and self.left <= 0 and time.perf_counter() - self.t > WAIT_S:
                self.pipe = None
        if self.out is None and self.pipe is None:
            self.bit()
        if self.out is None or self.left > 0:
            return None
        self.work, (fine, answer) = None, self.out
        self.error = None if fine else answer
        return (answer if fine else None,)

    def bit(self):
        """The other process is gone: some of the work here, with its own lens; the driving finds its lens as it was"""
        mine, t = list(self.lens), time.perf_counter()
        try:
            if self.bits is None:
                what, facts = pickle.loads(self.work)
                self.bits, self.own, self.used = what(*facts), mine, 0.0
            self.lens[:] = self.own
            while self.out is None and time.perf_counter() - t < BIT_S:
                next(self.bits)
            self.own = list(self.lens)
        except StopIteration as e:
            self.out = True, e.value
        except Exception as e:
            self.out = False, "%s: %s" % (type(e).__name__, e)
        finally:
            self.lens[:] = mine
        self.used += time.perf_counter() - t
        if self.out is None and self.used > MOST_S:
            self.out = False, TOO_LONG
            self.drop()

    def drop(self):
        """Work that is not wanted any more: when it ends it puts the lens back as it was when it began, the driving has another one by now"""
        if self.bits is not None:
            mine = list(self.lens)
            self.bits.close()
            self.bits, self.lens[:] = None, mine


def done(work, most=None):
    """(True, answer) or (False, what went wrong). most: given up after so many seconds"""
    try:
        (what, facts), t = pickle.loads(work), time.perf_counter()
        bits = what(*facts)
        while True:
            try:
                next(bits)
            except StopIteration as e:
                return True, e.value
            if most and time.perf_counter() - t > most:
                bits.close()                                                        # it puts the lens back
                return False, TOO_LONG
    except Exception as e:
        return False, "%s: %s" % (type(e).__name__, e)


def serve(pipe):
    while True:
        try:
            q = pipe.recv_bytes()
            pipe.send((int.from_bytes(q[:4], "big"), done(q[4:], MOST_S)))
        except (EOFError, OSError):
            return