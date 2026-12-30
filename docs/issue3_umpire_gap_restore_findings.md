# Umpire gap restore findings (not in this change)

The umpire gap restore was dropped from issue 3. It converted boxes one by one, which is the wrong level: on DN it picked 436 boxes across 44 tracks, while a game has only two umpires.

## What the review found

Crops were saved under ~/fieldhockey/AI/_leon_issue3_ump on the Mac (sheet_dn_picks.jpg, sheet_all_0.jpg to sheet_all_3.jpg, sheet_mid_0.jpg to sheet_mid_3.jpg, sheet_suspects*.jpg, sheet_check4.jpg to sheet_check6.jpg, sheet_keep.jpg).

Confirmed player or non-umpire conversions in the 436:
- track 358: box spans the umpire above and a blue player in front below
- track 1543: box on a blue player in front of the umpire
- track 1736: white player in front of the umpire on the lower-body frames
- track 1774: white player, including frame 11704
- tracks 405 and 1643: seated sideline people
- track 367 frame 9829: player

Many other picks were real umpires, including lower-body fragments of the DN 04:25 umpire on track 1345.

## Tightening tried

A cause-based filter was simulated, not committed:
- top-aligned boxes: the part level with the stacked umpire upper body must be closer to the learned umpire shirt than to either team, and the box must not extend far below the umpire path
- lower-body boxes: the box must be centred under the umpire

That kept all 10 drawn 04:25 frames on track 1345, but still kept 371 boxes across 38 tracks, and track 1774 frame 11704 still looked like a player. Confirmed precision was not 100%.

## Later fix

DN 04:25 (track 1345 is the umpire but labelled A) is to be fixed at track level: a whole track whose learned kit matches the per-game third kit becomes umpire, with at most two umpire tracks alive at once.
