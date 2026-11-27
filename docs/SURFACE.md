# The surface: worlds by name, acts, looks, clocks, and an MCP that carries them

A position, for the lead to argue with. Nothing here is built. It is the design asked for on 2026-11-27, before any
code: a journal, and on it an MCP server through which an agent looks, acts and controls time, made fully expressive
as early as it can be. It follows `docs/rust/position.html` (sections 1, 4, 5 and 8b) and reads the Python's
`docs/JOURNAL.md` and `docs/PORTS.md` as its feature reference. It changes no physics.

Every claim is marked where it is not plain design: **measured** (on this branch), **cited** (read where another
source reports it: the primary was not read), **opinion**, or **open** (the lead's to decide; gathered in §12).

## 0. The position in one paragraph

goo's surface is two functions over worlds that are named by their content. `act(world, acts)` gives a new world and
a receipt, or a refusal and nothing changed. `look(world, observer)` gives a reading and changes nothing. A world's
name is a digest of the acts that made it and the state they made, so the name is the handle, the journal is the
chain of names, and undo, fork and rehearsal are not operations: they are which name the next call carries. The MCP
adds nothing to this. It is a transport, and since its July 2026 revision the protocol itself is stateless and asks
servers to pass state as handles in ordinary arguments (**cited**, §8), which is what goo's immutable tiles already
are.

## 1. What "fully expressive" has to mean

Three properties, each a test.

```text
whole     whatever the engine can lawfully do can be asked for through the surface, and only through it. Test: the
          window's eight scenes, living paint's checkpoints and every test that lays a painting are journals; the
          functions that put amounts into cells are private to the crate that owns ports, so a second way does not
          compile
closed    nothing else can be asked for: no call takes an amount for a cell, a colour, or a flag that stands for a
          mechanism. Test: the vocabulary is one type, and every member of it is a body, a port, a clock or a
          description
honest    what goo cannot do yet is in the vocabulary and answers "not modelled", with the reason and what it waits
          for. Test: every act in the vocabulary has an example that parses, and one of two outcomes
```

"As early as it can be" then means breadth before depth: the whole vocabulary and every way of describing things
(substances, paints, regions, observers) stand first, over what the Rust does today, and each later piece of
physics fills in acts that are already named. §11 gives the order.

One consequence is worth saying before the detail. **Living paint needs no act of its own.** It is three
descriptions under laws every substance has (`docs/LIVING.md`). If a painter can bring a description through the
surface, then living paint is something done *with* goo through the MCP, and "nothing in the engine may know that
a substance is alive" becomes a property anyone can check by reading a journal.

## 2. The nouns

The position's, unchanged: a **description** goes in, common laws act, a **body** couples to the world through
**ports**, an **observer** holds a snapshot, every **act** returns a **receipt**. The surface adds two.

```text
world     everything an act can change: the panel's films and strata, the bodies and what they hold, the
          environment, the clock, the descriptions in use. Immutable. A table of tiles and a few small records
name      a world's digest: of its parent's name, the act that made it (in canonical form, with what the engine
          chose: a seed, the steps it took), and its state. The first world's name is the digest of its description
```

A name is to a world what a commit is to a tree. Two journals that reach the same bits have different names and the
same **state digest**; both are given, so "is this the same painting" and "was it made the same way" are separate
questions with separate answers.

## 3. Worlds have names

- **Every call says which world it is about** (`at`) and every act returns the new name. The server keeps no
  current world. It may be stopped between any two calls and nothing is lost: a name is good for as long as the
  store holds that world, or holds its journal and can replay to it.
- **Undo is passing an older name. A fork is acting twice on one name. A rehearsal is an act whose result is not
  used.** None needs a tool. Tiles are shared between all of them (measured for a fork in the Python at 3 to 5 GB a
  painter; in the Rust a fork copies a table).
- **Two painters on one world do not collide.** Each gets a child. Nothing is locked.
- **An act is a pure function.** The same act on the same name gives the same name. A spray's seed is drawn from the
  world's name and the act, never from a clock, and written into the entry. So acts are idempotent, and a call that
  timed out can be sent again.
- **Labels** are the one mutable thing: a painter's name for a world (`main`, `before the glaze`), kept in the store
  for people and for the app. No act reads one.
- **The store** is a directory: tiles by content, worlds as small records, journals as text. It is a cache of what
  the journals say, and the journals are the truth.

**Open:** the width of a digest. goo-core's is 64 bits today, which is enough to compare two runs and not enough to
address a store by. The Python's picture cache used 128.

## 4. Acts

One vocabulary, defined once: a Rust type whose members carry their fields' units, ranges, defaults and one example.
From that one definition come the journal's parser, the MCP's schema, the listing a painter can ask for, and a test
that every example parses. Quantities are written with their units (`"0.25 mm"`, `"15 min"`, `"0.5 uL/s"`).

```text
describing   substance {a description, each number with its evidence}      ground {...}
             paint name, recipe {substance: share}                         mix name, parts {paint: parts}
bodies       fill vessel, paint, volume       tape name, region            peel name
             brush, blade, pad                                             not modelled: no mechanical port
sources      lay vessel, region, thickness    spray vessel, path, flow, duration, cone, droplet [, seed]
             pour, drop, drip                                              not modelled: need flow
air, ground  air [humidity, activity {name: a}, still_air]                 tilt, level: not modelled: need flow
the clock    wait for | until [, rate, where]   hold region   release      settle [where]: needs strata
```

- **All or nothing.** A list of acts is one call, done whole or refused whole. A recipe is a list.
- **A refusal is a value**: the reason, and "nothing changed". Kernels do not panic (position §7).
- **Regions and paths** are descriptions, as in the Python: `all`, `rect`, `disc`, `polygon`, `band`, `union`,
  `intersection`, `difference`; a point, a polyline, a smoothed polyline. In metres or in cells.
- **Describing a substance is an act.** The description is checked as it is loaded (units, ranges, a source for
  every number; the admissibility laws as the engine gains them, position §2) and the receipt says what it passed
  and failed. A substance that fails a law is not refused: it is flagged, as the contract has always had it.
- **What a cell can hold is limited by the kernels that have been written** (today: one to three liquids alone; one,
  two or three liquids with one population; two with two). An act that would need another is refused and says which.
  This limit is the engine's and is reported, not hidden: see §10.

The **receipt** is the position's four lines and the flags:

```text
matter    each substance, by account (wet, stratum, ground, body, reservoir, reaction): what moved, and the residual
energy    stored before and after by term; worked by each port; dissipated by each mechanism, each computed and not
          a remainder; dissipated[numerical], which is the remainder, with its sign
light     for a look: where each band went, and the residual
machine   seconds, cells worked, tiles written, against the budget
flags     privileges used and their amounts; impossible substances present and the laws they fail; a map used
          outside its domain; debts
```

A call's answer carries a line a person can read (`laid 18.4 uL of wash on 36,864 cells; matter closes to 3e-16`),
the residuals and the flags. The entries are kept in the store and given when asked for: they are long, and a
painter's context is small.

## 5. Looking

An observer holds a snapshot and has nothing to write to. Two kinds of reading, kept apart as the sheets keep
them apart:

```text
look      what goo-light makes of the world for a camera: light (overcast, a lamp and a sky), where the camera
          stands, exposure, a region, a scale. A picture, with the light ledger's residual and the name it was
          taken at. `against` another world gives the two side by side and where they differ
sensors   instruments, each named for what it is and returning what that instrument would: a spectrophotometer at
          a point, a glossmeter, a profilometer along a line, a balance for the panel, a hygrometer for the air
inspect   amounts and what the maps make of them, cell by cell: a share, a viscosity, a mobility. Drawn as a map
          and labelled one. Not a picture, and not something a painter has
```

`inspect` is the question. A painter is a controller under partial observation: it reads the world through looks
and declared sensors (SPEC §9). An agent building goo needs to see inside, as every sheet of living paint has. So
the server runs in one of two ways, chosen when it starts and visible to whoever reads its tool list: **lab**, with
`inspect`, and **glass**, without. **Open:** whether that is the right cut, and which is the default.

Every look and reading is written to a **notebook** beside the journal: which world, which observer, when. It is
never replayed. It is the record of what a painter had seen when it chose its next act.

## 6. Time

The phrase covers three things, and the design keeps them apart.

**The film's time** passes only by an act, `wait`. It takes a duration or a condition on a declared sensor
(`until`), and a wall-clock budget. It advances by whole steps, stops when the duration is reached, the condition
holds, the world is at rest (no tile changed: the rest of the wait costs nothing), or the budget is spent, and says
which. It returns how far it got. **The journal records what was done, to the step**: the entry holds the sizes of
the steps taken, and replay takes those steps and does not choose again. So a wait cut short by a slow machine
replays exactly on a fast one, and "step sizes are never computed as remainders" (the Python's lesson,
`docs/PORTS.md` §8.3) holds by construction. A long wait is several calls. Nothing blocks for minutes.

**The painter's clock** is the contract's (SPEC §8): a rate field on the world's dissipation. `hold` is rate 0,
`wait` with a `rate` and a `where` is slow or fast by region. These are privileges: no law is broken, and the
receipt books the integral of the rate. A negative rate is the impossible one and is booked to `debt[painter]`.
All of them are acts, in the journal.

**The painter's own time** is which world the next call names. Going back, branching, trying something and
dropping it. Not an act, not in any journal, and free.

## 7. The journal

A journal is the chain from a first world to a named one, as lines of JSON. It can be asked for from any name, and
given to any store, which replays it and returns the name it reaches.

```text
head     the engine's stamp: its commit, a digest of its arithmetic (the written kernels and goo's own functions),
         the digests of the descriptions in use
entry    n; the parent's name; the act as asked; what the engine chose (a seed, the steps); the clock before and
         after; the receipt's digest; the state's digest; the world's name; a line of summary; and the wall time,
         which is the one thing replay does not reproduce
```

**What it promises.** Under the same stamp, replay gives the same names, and so the same bits, on any machine and
any number of threads, and that is checked entry by entry. Under another stamp it replays and reports, quantity by
quantity, where it left the record; the states the store kept stay what they were, as pictures. This is the
position's "checkpoint, with the version in every journal". **Open**, and it is the oldest open question the
journal has: the alternative is to pin, and ship old arithmetic.

**Canonical form.** A name is a digest of text, so how an act is written (the order of keys, how a number prints)
is part of goo's arithmetic. The JSON is therefore ours: a small reader and one writer, in the journal's crate,
as the logarithm is ours. **Opinion**; the position allows serde at the edge, and this is the edge, but a
dependency that may change how a number prints would change every name.

## 8. The MCP

What the protocol is now. I could not read the specification from this container (its site is not an allowed
host), so everything in this table is **cited** from search results on the official changelog and the release
post, and is to be read in the specification itself before a line of the server is written.

```text
revision         2026-07-28 is the latest. Before it: 2025-11-25, 2025-06-18, 2025-03-26, 2024-11-05
stateless        the initialize handshake and protocol sessions are removed. Every request carries the protocol
                 version and the client's capabilities in _meta. A server must implement server/discover
state            "explicit, server-minted handles passed as ordinary tool arguments"
lists            tools/list does not vary by connection and is in a fixed order; list, read and discover results
                 carry ttlMs and cacheScope
tool schemas     inputSchema and outputSchema are full JSON Schema 2020-12; structuredContent may be any JSON value
long calls       tasks are an extension (io.modelcontextprotocol/tasks: tasks/get, tasks/update, tasks/cancel),
                 not core. A server may send to a client only while it is working on that client's request
deprecated       roots, sampling, logging
stdio            one JSON-RPC message to a line, no line breaks inside one
```

What it means for goo:

- **A world's name is the server-minted handle.** The protocol's turn to statelessness and the tile are one idea
  reached from two sides. Nothing in §3 was bent to fit it.
- **The same server is the host of position §8b.** Over stdio it is a child process of an agent in this
  repository. Over HTTP it is the world on the NVIDIA machine with the Mac as its window. A stateless protocol
  makes those the same program with two front doors.
- **`wait`'s budget replaces tasks.** A call that returns what it got done, with a name to carry on from, needs
  no extension. Tasks can come later for a client that prefers them.
- **Older clients still open with `initialize`.** The server answers both lifecycles (§8.2).

### 8.1 The tools

Few, and named for what the lead asked for. Each is the journal's vocabulary or a reading, nothing of its own.

```text
new         a description of a panel (size, cell, ground, air) -> the first world's name
act         at, acts [one or many, all or nothing] -> the new name, a summary and residuals for each, the flags
wait        at, for | until, budget [, rate, where] -> the new name, how far it got and why it stopped
            (the same as act with one wait: its own tool because it is the call a painter makes most)
look        at, light, camera, region, scale, exposure [, against] -> a picture, the light ledger's residual
read        at, what: a sensor | the ledger | a receipt in full | the history | what differs from another world
inspect     at, what, region -> a map, labelled one                                           lab only
vocabulary  -> every act with its fields, units, an example, and whether it is modelled; the kernels written;
            the library's substances with their sources
journal     export from a name | replay a text -> a name, and where it left the record if it did | label
```

- **A tool per act was the other choice.** It gives each act a typed schema of its own and fills an agent's
  context with twenty of them, and a list of acts needs the union anyway. One `act` whose schema is the union,
  and `vocabulary` for the long form. **Open.**
- **Answers are short by default.** A summary line, the residuals, the flags, the name. A picture is bounded
  (longest side a few hundred cells unless a region asks for more) and also written to the store as a file, so a
  person can open what the agent saw.
- **Hints.** `look`, `read`, `inspect`, `vocabulary` are read-only. `act` and `wait` are idempotent and destroy
  nothing: no world is ever changed.
- **The server writes only inside its store.** No argument is a path.

### 8.2 The client

Claude Code is the first client: the agents that work in this repository. From its documentation as read on
2026-11-27 by an agent sent to read it (**cited**: I have its report, not the pages):

```text
registering      .mcp.json at the repository's root: {"mcpServers": {"goo": {"type": "stdio", "command": ...,
                 "args": [...]}}}. A person approves it once in a terminal; a cloud session with one repository
                 loads it without asking
names            a tool is mcp__goo__look to the model; a full name over 128 characters is dropped
answers          25,000 tokens by default; text over 50,000 characters goes to a file and the model is told the
                 path; a tool may raise its own limit to 500,000 characters; a refusal over about 11,000
                 characters keeps its first and last 5,000
pictures         a PNG in an answer is shown to the model, scaled if it must be, and the original is saved to a
                 file. Pictures count against the 25,000 tokens
long calls       a call still running after 2 minutes is moved to the background; a stdio call that sends nothing
                 for 30 minutes is dropped, and progress notifications count as something
many tools       only names and the server's instructions are loaded at first; descriptions are fetched when
                 searched for, and cut at 4,096 characters if loaded up front
not stated       whether structuredContent reaches the model; which revision of the protocol it speaks beyond
                 2025-11-25
```

So: `wait`'s budget defaults to 20 s, far inside the two minutes. Everything a painter needs from an answer is in
its text, and the structured copy is a convenience, since nothing says the model sees it. A picture is bounded so
that it and its line of text fit with room to spare. The server's instructions carry the one paragraph an agent
needs before its first call: every call names a world, an act returns the next name, ask `vocabulary` for the rest.
And the server has to answer the older lifecycle as well as the new one until the client is known to speak the
new one.

One practical thing follows from the first row. The command has to start a server in a second or two, so it runs a
built binary, and a cloud session's environment builds it in its setup script.

### 8.3 A session, as it would read

```text
-> new   {"size": [192, 192], "cell": "0.25 mm", "ground": "paper", "air": {"humidity": 0.5, "still_air": "5 mm"}}
<- {"world": "w:3f9c41d2...", "t": "0 s"}

-> act   {"at": "w:3f9c41d2...", "acts": [
           {"paint": "wash", "recipe": {"water": 0.936, "gum arabic": 0.06, "hematite": 0.004}},
           {"fill": "cup", "paint": "wash", "volume": "1 mL"},
           {"lay": "cup", "region": "all", "thickness": "8 um"}]}
<- {"world": "w:a41e07b9...", "summary": ["a paint of 3 substances", "cup holds 1 mL",
    "laid 18.4 uL on 36,864 cells; matter closes to 3e-16"], "flags": []}

-> wait  {"at": "w:a41e07b9...", "for": "15 min", "budget": "20 s"}
<- {"world": "w:77b0c3aa...", "advanced": "900 s", "stopped": "reached", "steps": 450,
    "summary": "water left 1.2 %; nothing else left; numerical dissipation 2e-9 of what the law dissipated"}

-> look  {"at": "w:77b0c3aa...", "scale": 2}
<- a picture, and {"light": "closes to 1e-13", "cells worked": 343, "at": "w:77b0c3aa..."}

-> wait  {"at": "w:a41e07b9...", "for": "15 min", "where": {"disc": [96, 96, 40]}, "rate": 0}
<- {"world": "w:0c55e1f0...", ..., "flags": ["privilege: held 5,027 cells for 900 s"]}
```

The last call goes back to the wet wash and dries it again with a disc held: a fork, by naming the older world.
The numbers in the answers are made up to show their form.

## 9. How it is laid in crates, and what compiles

The position's layering, with the names the Rust has now and one more leaf.

```text
goo-world     the world: private state, steps that return receipts. No public function takes amounts for cells
goo-ports     bodies and acts: fn(&World, &Act) -> Result<(World, Receipt), Refusal>. The only crate that may hand
              the world matter, through one port the world offers (a deposit from a body, booked body -> wet)
goo-journal   the vocabulary, canonical JSON, names, the store, replay, the notebook
goo-mcp       a leaf: JSON-RPC on stdio, the tool schemas written from the vocabulary. No physics
goo           a command line over the same calls, for a shell and for the build service
view, goo-living, the tests                                            clients of goo-journal: scenes as journals
```

- "No way to change the world except a law or a booked act" is then two facts the compiler holds: the world's
  fields are private to goo-world, and the deposit port is the only way in. `Panel::from_fn` stops being public.
- The receipt and the ledger are a type the Rust does not have. Today a step returns its own small struct
  (`Exchanged`, `Diffused`). Designing that type is the first piece of real work under the surface.

## 10. What the engine owes the surface

```text
the surface needs               today                                           so
a receipt and ledgers           each step's own struct; no accounts             designed first (§9)
a world that is one value       a Panel<P>, a Paste<NL, NP>, an Air, held by    a World that owns them, with private
                                whoever runs the scene                          fields
substances chosen at run time   the numbers of liquids and populations are      the hard one: a world whose shape is
                                types, fixed when goo is compiled               data, over kernels that stay typed
lay, fill, paint, mix           none; scenes write cells                        small: bookkeeping and one port
spray                           none                                            small: seeded droplets onto cells
air                             exchange::Air                                   there
wait                            exchange and diffusion steps, the step given    a step chosen from the state; rest
                                by the caller                                   detected by tiles unchanged
hold, a rate by region          none                                            a rate on each cell's exchange and
                                                                                each face's flux
tape                            none                                            a shut face: small without flow
look, a lamp and a camera       goo-substance's Look and Lighting               there
sensors                         a spectrum for a cell; amounts                  small
describing a substance          a struct in Rust, with sources                  a reader, and the checks at load
settle, strata                  none                                            living paint's R7
pour, drop, drip, tilt          none                                            flow
brush, blade, pad               none                                            a mechanical port: after flow
reactions                       none                                            living paint's R2; then a description
```

The third row is where this design is most likely to cost more than it looks (§13).

## 11. The order

```text
J0  The spine      names, the store, canonical JSON, the journal, replay; World and a first receipt; new, act
                   (paint, fill, lay, air), wait, look, read (ledger, history), vocabulary; the MCP on stdio.
                   Accepted when R0's wash, made by an agent through the MCP, has R0's bits, replays to them, and
                   its sheet shows the journal beside the look
J1  The breadth    describing a substance through the surface; spray, tape, hold and rates; the sensors; inspect
                   and the two ways of running; regions and paths in full; labels; what differs between two
                   worlds; the command line. Accepted when the window's scenes and living paint's R1 are journals
                   and Panel::from_fn is private. From here the surface is whole for what the Rust can do
then               living paint's R2 onward, each checkpoint's recipe a journal an agent can run. R2 (reactions)
                   and R3 (interfaces) arrive as things a description can say. Flow, strata and the mechanical
                   bodies fill in acts that have been in the vocabulary, answering "not modelled", since J0
```

R1 stays as it is. Its program lays its panel with `Panel::from_fn`, and is the last that will.

## 12. Yours to decide

1. **Stateless, by name** (§3): every call carries `at`, and there is no current world. The alternative is a session
   with a cursor, as the Python had.
2. **One `act` tool or a tool for each act** (§8.1).
3. **Lab and glass** (§5): whether an agent may inspect, and how that is told apart from painting.
4. **Substances by description through the surface, at J1** (§4). On Friday I said library only. Fully expressive
   says otherwise, and living paint as "three descriptions" needs it.
5. **What a journal promises across versions** (§7): checkpoint, or pin.
6. **The journal records the steps taken** (§6), so replay does not choose step sizes again.
7. **Our own JSON** (§7), because a name depends on how a number prints.
8. **The digest's width** (§3), and whether the store ever forgets a world.
9. **The order** (§11): J0 and J1 before living paint's R2.

## 13. Where this is most likely wrong

1. **A world whose shape is data.** Today the number of liquids is a type parameter and the kernels are written for
   each shape. A surface that takes substances at run time needs a world that picks a kernel by what a tile holds.
   The position has sparsity at the tile for this reason, and none of it is built. If it is slow or ugly, J1 slips
   and J0 ships with the shapes the Rust has, which is still a whole surface for four substances.
2. **Pictures in an agent's context.** A look costs the reader tokens. If the bound that keeps that cheap also
   makes a painting unreadable, looking has to become several small looks, and the tool should help with that.
3. **The protocol, unread.** §8 is from search results. The stateless lifecycle is the part this design leans on.
4. **Statelessness against a hot world.** A megapixel world should not be read from disk for each call. The server
   keeps recent worlds in memory. That is a cache and not protocol state, but it is where a bug would make two
   calls disagree.
5. **Steps in the journal.** A long drying is thousands of steps. Run-length coded they are short, but the
   journal stops being something a person writes by hand for a `wait`: a hand-written one says `for`, and the
   engine fills in the steps the first time it runs.
6. **`until`.** A condition on a sensor is a small language. It can grow into a way of scripting the world from
   outside the journal's vocabulary, and should stay one comparison.
