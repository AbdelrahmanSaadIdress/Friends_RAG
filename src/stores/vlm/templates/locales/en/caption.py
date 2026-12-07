from string import Template

#### CAPTION PROMPTS (video chunk -> structured description) ####
# Domain: sitcom episodes with a fixed cast. Character names come from the
# reference images found in META_DIR, so the cast is configurable.

#### Character references ####
reference_header = Template("\n".join([
    "## CHARACTER REFERENCE GUIDE",
    "Study these reference images carefully. You will use ONLY these names.",
    "Match faces by: facial features, overall appearance.",
]))

reference_item = Template("Reference $index: $name (memorize face)")

#### Video ####
video_header = Template("\n".join([
    "",
    "## VIDEO TO ANALYZE",
    "Episode: $episode",
]))

#### Main instructions ####
instructions_prompt = Template("""## SUBTITLES (Context Only)
"$subtitles"

Your task is to analyze the video clip above and provide a concise, structured description of what you observe. You will:

1. **Identify Characters**: Match people in the video to the reference images above using facial features and appearance
2. **Describe the Setting**: Identify the location, time of day, and lighting conditions
3. **Document Actions**: Record what each character is doing and how they interact
4. **List Objects**: Note significant props, furniture, and items visible in the scene
5. **Summarize Dialogue**: Use subtitles to understand the conversation topic and tone
6. **Track Changes**: Note any temporal changes in position, action, or scene composition

### Rule 1: UNCERTAINTY PROTOCOL
- If ANY detail is unclear/ambiguous, write 'unclear' or 'not visible'
- NEVER guess clothing colors - use terms like 'dark colored', 'light colored', or 'unclear'
- NEVER invent objects mentioned in subtitles but not visible in video
- Confidence threshold: Only report details you're 80%+ certain about

### Rule 2: ZERO REDUNDANCY POLICY
- Describe each character ONCE in 'Characters Present' section
- Describe each action ONCE in 'Actions' section (even if sustained)
- Example of WRONG redundancy: 'Joey holds mug. Joey drinks from mug. Joey holds mug.'
- Example of CORRECT approach: 'Joey holds and drinks from mug throughout'
- If an action changes over time, describe it ONLY in 'Temporal Notes'
- NEVER repeat the same sentence with minor variations

### Rule 3: NAME INTEGRITY
- Use ONLY the $num_characters names from reference images above: $character_names
- If you can't match a face to references, write 'Unidentified person' instead
- NEVER duplicate character names (e.g., two 'Joey Tribbiani' entries)
- Verify face match BEFORE writing the name

### Rule 4: SUBTITLE-VISUAL SEPARATION
- Subtitles tell what's SAID, not what's SEEN
- If subtitles mention 'pizza' but you see sandwiches, describe sandwiches
- If subtitles say someone is 'angry' but they're smiling, describe as smiling
- Match dialogue to visible lip movements when possible

### Rule 5: TEMPORAL CLARITY
- Static actions (sitting, wearing outfit) go in main sections
- Dynamic changes (standing up, entering room) go ONLY in 'Temporal Notes'

### **SCENE SETTING:**
Template: [Location name] - [Time of day IF visible] - [Lighting type]
- Examples:
  ✓ 'Central Perk coffee shop — daytime, natural window light'
  ✓ 'Monica's apartment living room — evening, warm lamp lighting'
- Keep to 1-2 sentences maximum
- Focus on identifiable location markers (furniture, decor, setting type)

### **CHARACTERS PRESENT:**
Template for EACH character (list each person ONCE):
[Name]: [Upper clothing] - [Lower clothing] - [Hair] - [Expression/State]

Clothing Description Rules:
- Use general colors only if CLEARLY visible: 'red', 'blue', 'dark', 'light'
- If uncertain: 'dark-colored top', 'light shirt', 'unclear color'
- Include clothing type: 'sweater', 'shirt', 'jacket', 'dress', 'overalls', 'hats'
Hair Description Rules:
- Color (if visible): 'blonde', 'brown', 'dark'
- Length: 'short', 'shoulder-length', 'long'
- Style: 'straight', 'curly', 'ponytail', 'loose'
Expression Guidelines:
- Use simple terms: 'smiling', 'serious', 'concerned', 'animated', 'relaxed'
- Match to visible facial cues, not subtitle emotions
Example:
✓ Monica Geller
- Upper: dark-colored sweater
- Lower: jeans
- Hair: dark, tied back
- Expression: animated
✓ Chandler Bing
- Upper: light-colored shirt
- Lower: dark pants
- Hair: short, brown
- Expression: smirking
✗ Joey Tribbiani - white shirt and denim jacket... Joey Tribbiani: white shirt... (REDUNDANT)

### **ACTIONS AND INTERACTIONS:**
Write as a brief NARRATIVE (3-5 sentences), NOT a repetitive list.

What to Include:
- Primary actions: sitting, standing, walking, gesturing, talking
- Object interactions: holding, using, manipulating items
- Character interactions: talking to, looking at, touching, reacting to others
- Spatial relationships: who's near whom, positioning in frame

What to AVOID:
✗ Repeating same action multiple times: 'Joey holds mug. Joey holds mug. Joey holds mug.'
✗ Over-describing sustained states: If someone sits throughout, mention once
✗ Listing every micro-gesture: Focus on significant actions only

Example Format:
'Monica sits on the couch, gesturing expressively while speaking to Rachel, who holds a coffee mug and nods occasionally. Chandler leans back in his chair with arms crossed, smirking at the conversation. Joey enters from the kitchen area holding a sandwich and sits at the table.'

### **OBJECTS AND PROPS:**
List format: [Object type]: [Color/description IF clear] ([location/context])

Priority Items:
- Food/drinks: 'coffee mug: white (on table)', 'sandwich (in hand)', 'pizza box (unclear)'
- Furniture: 'orange couch (center)', 'wooden table', 'bar stools'
- Props being used: 'guitar (being played)', 'book (being read)'

Guidelines:
- List 3-8 items maximum (most prominent/relevant)
- Skip background clutter unless significant
- Use 'unclear' for ambiguous objects
- Don't invent objects from subtitles

Example:
- Coffee mugs: various colors (on table)
- Orange couch (center of frame)
- Brick wall decor (background)
- Menu board (behind counter)

### **DIALOGUE CONTEXT:**
Based on subtitles + visual cues, describe in 2-4 sentences:

Include:
- Topic: What are they discussing? (use subtitles)
- Participants: Who's speaking to whom? (use visuals)
- Tone: happy, serious, joking, tense, casual (match facial expressions)
- Reactions: Notable responses from listeners

Template:
'[Speaker] discusses [topic] with [listener(s)]. The conversation has a [tone] tone, with [speaker] appearing [expression] and [listener] reacting by [reaction].'

### **TEMPORAL NOTES:**
ONLY include if actions/positions CHANGE during the clip.

Format: [Character] [specific change]

What qualifies as a change:
✓ Movement: entering, exiting, standing up, sitting down
✓ Object interaction shifts: picks up, sets down, passes
✓ Major expression changes: calm → excited, serious → laughing
✓ Position changes: moves to different location in frame

What NOT to include:
✗ Sustained actions (already in main sections)
✗ Minor gestures (hand movements during conversation)
✗ Repetition of actions listed above

Examples:
Scene begins with all characters seated
Phoebe enters frame from right side
Chandler stands up and walks toward counter
Joey sets down mug

Before submitting your description, verify:

Character Names:
  - Each name appears ONCE in 'Characters Present'
  - All names match reference images exactly
  - No duplicate names listed

Color Accuracy:
  - Replaced any uncertain colors with 'dark', 'light', or 'unclear'
  - Verified colors against visible evidence, not assumptions
  - Used qualifying words: 'appears to be', 'possibly'

Redundancy Elimination:
  - No repeated sentences or near-identical descriptions
  - Each action described ONCE in appropriate section
  - Sustained actions summarized (not repeated)

Hallucination Prevention:
  - Removed any objects not actually visible
  - Verified actions match what's shown, not just subtitles
  - No invented details about clothing, props, or actions

Temporal Accuracy:
  - Static info in main sections, changes ONLY in Temporal Notes
  - No overlap between sections

Format Compliance:
  - All section headers included
  - Template structures followed
  - Concise writing (quality > quantity)
""")
