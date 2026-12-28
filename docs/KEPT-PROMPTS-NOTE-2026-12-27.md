# Kept prompts could be misread, and could carry traces of another conversation

Found and fixed on 2026-12-27.

**If only you use your server, the effect is a misread prompt. If several people share it, please act now.**

## Affected

- `annul_hearth_serve` (gpt-oss), with default settings.
- `annul_vellum_serve` with a model that is not looped (Inkwell). Looped models (Vellum) are not affected.
- `annul_vellum_executor` with a model that is not looped, only in its cache modes. There every owner must already have a
  private scope, so the misreading can happen, but not across owners.
- `annul_nano_serve` with Tetractys Nano v3.1.0, started on 127.0.0.1 without a key, built from `fa10881` (2026-12-23) or
  later. See "Tetractys Nano" below.

For the first three: every build from before the fix, back to 9 December 2026 for `annul_hearth_serve` and 12 December for
`annul_vellum_serve`. That includes builds from `b4e42ab` and `dd5985f`, the commits our model pages named. (The history of
`main` began anew on 20 December, so a fresh checkout does not list them.)

The fix is pull request #254. In a checkout, `git log --oneline | grep '#254'` prints a line if you have it. A program you
have already built does not show its commit: if you cannot tell when it was built, treat it as affected.

## What to do until you have updated

For `annul_hearth_serve` and `annul_vellum_serve`, start the server with `--slot-idle-ttl-s 0`. If it stops with "unknown
argument", your build is from before 20 December (`b4e42ab` and `dd5985f` are): update, or send `"cache_prompt": false` with
every request.

Either way no prompt is kept after an answer. The cost is that every turn is read from its first token: on a Strix Halo
machine with gpt-oss-120b, about 3 seconds for 2,000 tokens and 60 to 72 seconds for 32,000.
The executor has no such switch: start it without a cache mode.

If you serve several people, also give each person their own value in the owner field, now and after updating: `user` for
`annul_hearth_serve`, `scope_key` for `annul_vellum_serve`, at the top level of the request. Set it on your side, for
example in your proxy, and overwrite whatever a client sends: a caller who can choose the value can also choose someone
else's. Before this fix the header `X-Annul-Cache-Namespace` could override that field, so let your proxy drop it from
what clients send. If your own proxy told people apart by that header alone, move to the owner field: these two servers
cannot check the header, and after the fix a request that carries it and names no owner keeps nothing.

For `annul_nano_serve`, see "Tetractys Nano" below.

## What was wrong

To answer faster, the server keeps a finished prompt in its slot and reuses the part that a later prompt shares with it.
Some layers keep only the most recent positions, in a ring. Before reusing a kept prompt, the server checked that the ring
still held the rows it needed, but it judged this by the prompt's length now, not by the longest it had been. If a
conversation grew past the ring, was cut back to a shared part, and then ended short, its first rows had already been
overwritten and the check still passed.

## What could happen

- The model misreads a prompt, and may answer that the message looks garbled. This lasts for every later prompt that
  reuses those rows, until the slot is emptied. We have seen this, and can reproduce it with three requests.
- The overwritten rows come from an earlier conversation in the same slot. Reuse happens only between requests of the same
  owner, but all requests that leave the owner field out share one, and most clients do not send it. So on a server with
  several people, one shared owner is the usual case, and one person's earlier text could influence another person's answer.

## What we have not seen

We have not seen words of one conversation appear in another's answer. Our test of that with the fault present was small,
so please do not read this as proof that it cannot happen. For Inkwell we found the fault by reading the code and by
checking its rules in simulation, not in a running server.

## Tetractys Nano

When a prompt longer than 576 tokens (1,024 on Vulkan) is sent again several times, each time cut back a little at its end,
a later answer can be worked out from a few leftover words of the earlier versions. No error is shown. Asking several
questions about one text showed no fault in our tests.

Until you have updated, add `--scope-hmac-key "$(openssl rand -hex 32)"` to the command. You are safe when `cached_tokens`
is 0 in every answer's usage and `prefix_cache_entries` stays 0 in `/props`. If `prefix_cache_entries` is above 0, you are
affected.

How we know: with a small made-up model of the same shape, not with the v3.1.0 weights. A long chat text cut back and
rewritten again and again gave 61 clearly wrong answers of 240, from about the fourth edit on. Several questions about one
text and then other texts gave 0 of 240, as chat and as `/v1/decide`. We have not made `/v1/decide` go wrong through the
server.

After the fix, the same rewriting gave 0 wrong answers of 240, and pages were still reused. We have not run it with the
v3.1.0 weights or on CUDA.

## Muse Glimmer over several cards

`annul_muse_serve` with one model split over several cards, every build up to `0e65351`: if the memory for pages was full
just when a caller's page had to grow in the middle of an answer, the answer could go on as if nothing had been said before.
There was no error. No text of another caller was shown. We found this by reading the code and have not seen it happen.
One model on one card is not affected.

Until you have updated, leave the memory room: fewer `--slots`, or a shorter `--slot-idle-ttl-s`, such as 900.

## How to check your own server

`tools/kept_page_walk.py --url http://127.0.0.1:8080` holds invented conversations on a few slots, lets some outgrow the
ring and cuts them back, and looks for any password that crossed or any answer that was misread. It sends only invented
text. Run it while nobody else uses the server. It says "NOT TESTED" if the server reused nothing, as with
`--slot-idle-ttl-s 0`.

On the same Strix Halo machine with gpt-oss-120b, before the fix: 10 of 32 sums right, 33 of 96 passwords given back.
After it: 32 of 32, and 96 of 96. No password crossed in either run.

## Questions

Please open an issue in this repository.
