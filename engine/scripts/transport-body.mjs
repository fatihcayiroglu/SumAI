// Explicit byte-counted queue at the Node/Web stream boundary, independent of
// the source's highWaterMark or Node's default adapter strategy. This is a
// backpressure threshold, not a hard cap on a single chunk or total RSS.
import {Readable} from 'node:stream';
export const TRANSPORT_QUEUE_BYTES=16_384;
export function transportBody(incoming){
  return Readable.toWeb(incoming,{strategy:new ByteLengthQueuingStrategy({highWaterMark:TRANSPORT_QUEUE_BYTES})});
}
