# 2026-12-23: Files' answers end with the run that asked

A program that ended while Files was still reading for it left an answer behind. Files kept it in its
reply queue, because the row took no messages, and handed it to the next program started in that row.
Every run numbers its requests from 1, so the next program could take it as the answer to its own
request with the same number. On the x17 (v638) that showed as "no such file" for a file that was
there, a 13 ms read "done" after 10 ms, and a short first read; the run after that was right again.

Files now drops what an ended run was owed before it acknowledges the exit, and the row cannot run
again before that. The queue is its own file (`servers/sexfiles/src/reply_queue.rs`) with host tests.
A dropped answer is logged as `[files.fs.reply.forgotten]`.

Not changed: the kernel lets a service answer a caller once per accepted call, and dropping an answer
does not lower that count, so Files keeps a spare right to answer the row's next run. Files is trusted
and drops the answer. The kernel thread owns the follow-up: clear what is owed to a row when its run is
retired, together with a "gone, drop it" result of the reply call that every retry loop knows.
