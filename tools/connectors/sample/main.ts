// Sample connector: each poll is one "round" of synthetic notes.
//
// Round n yields two batches:
//   1. notes rn-a and rn-b, checkpoint { round: n, step: 1 }
//   2. note rn-c and a delete of rn-a, checkpoint { round: n }
// so a successful poll leaves two more notes, and the next poll continues
// from the stored round. It runs in the sandbox with no grants at all.

import { Connector, del, type PollResult, upsert } from "@gety-ai/connector-sdk";

type Config = { topic?: string; delay_ms?: number; probe?: string };
type State = { round: number; step?: number };

export default class SampleNotes extends Connector<Config, State> {
  async *poll(): AsyncGenerator<PollResult> {
    const round = (this.lastState?.round ?? 0) + 1;
    const topic = this.config.topic || "galaxy";
    console.info(`sample poll round ${round} about ${topic}`);

    // The data folder is writable and survives between polls.
    await Deno.writeTextFile(`${this.dataDir}/last-round.txt`, String(round));

    if (this.config.probe === "read_home") {
      // Not granted by the manifest: the poll fails with a permission error.
      await Deno.readTextFile(this.expandHome("~/.gy-sample-probe"));
    }

    yield {
      updates: [upsert(this.note(round, "a", topic)), upsert(this.note(round, "b", topic))],
      state: { round, step: 1 },
    };

    if (this.config.probe === "spin") {
      // Ignores cancellation entirely: the host has to kill the process.
      for (;;) { /* busy */ }
    }
    await this.pause();

    yield {
      updates: [upsert(this.note(round, "c", topic)), del(`r${round}-a`)],
      state: { round },
    };
  }

  private note(round: number, part: string, topic: string) {
    return {
      id: `r${round}-${part}`,
      title: `Round ${round} note ${part.toUpperCase()}`,
      content: `# Note ${part}\n\nThe ${topic} observatory report, round ${round}.`,
      content_format: "markdown" as const,
      doc_type: "sample:note",
      doc_updated_at: new Date(Date.UTC(2026, 10, round, 12, 0, 0)).toISOString(),
      metadata: { url: `https://notes.example/${round}/${part}`, created_at: "2026-11-01T09:00:00Z" },
    };
  }

  private pause(): Promise<void> {
    const ms = Number(this.config.delay_ms ?? 0);
    if (ms <= 0) return Promise.resolve();
    return new Promise((resolve) => {
      const timer = setTimeout(resolve, ms);
      this.signal.addEventListener("abort", () => {
        clearTimeout(timer);
        console.warn("sample poll cancelled");
        resolve();
      }, { once: true });
    });
  }
}
