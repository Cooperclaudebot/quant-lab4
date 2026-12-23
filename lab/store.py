"""Permanent record (SQLite). One transaction per account per day: a crash leaves either the whole day or nothing."""
import json, os, sqlite3, time; from .data import ROOT
DB=os.path.join(ROOT,'state','lab.db')
SCHEMA='''create table if not exists accounts(id text primary key, book text, strat text, role text, started int, state text, updated real);
create table if not exists days(acct text, day int, eq real, dd real, at real, on_time int, primary key(acct,day));
create table if not exists events(id integer primary key, acct text, day int, type text, sym text, body text, on_time int);
create unique index if not exists once on events(acct,day,type,sym,body);
create table if not exists changes(id integer primary key, at real, book text, kind text, body text);
create table if not exists experiments(key text primary key, at real, book text, body text);
create table if not exists health(id integer primary key, at real, level text, what text, body text);
create table if not exists meta(k text primary key, v text);'''
def open_db(path=None): c=sqlite3.connect(path or DB,timeout=30,isolation_level=None); c.executescript(SCHEMA); c.row_factory=sqlite3.Row; return c
def log(c,level,what,body=''): c.execute('insert into health(at,level,what,body) values(?,?,?,?)',(time.time(),level,what,str(body)[:500]))
def change(c,book,kind,body): c.execute('insert into changes(at,book,kind,body) values(?,?,?,?)',(time.time(),book,kind,json.dumps(body)))
def meta(c,k,v=None):
    if v is None: r=c.execute('select v from meta where k=?',(k,)).fetchone(); return json.loads(r[0]) if r else None
    c.execute('insert into meta values(?,?) on conflict(k) do update set v=excluded.v',(k,json.dumps(v)))
