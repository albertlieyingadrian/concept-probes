"""Concept spec for "cat".

Content is organized in three tiers so the resulting probe learns the
concept rather than a literal string match:

1. Template x term cross product ("direct" examples) - identical syntax,
   only the animal term differs between the positive and negative side.
2. Free-form paraphrases that describe cat/non-cat behavior without ever
   naming the animal, forcing the probe to rely on semantic content.
3. Lexical controls - sentences containing the literal substring "cat"
   (category, concatenate, CAT scan, ...) with the concept absent. These
   are held out of train/val/test and used only as a diagnostic check.
"""

from concept_probes.concepts.base import ConceptSpec

TEMPLATES = [
    "The {x} slept on the sofa.",
    "A young {x} chased the toy.",
    "The {x} made a sound near the door.",
    "She adopted a {x} from the shelter.",
    "The {x} sat by the window.",
    "The {x} knocked something off the table.",
    "He took a photo of the {x}.",
    "The {x} followed her into the kitchen.",
    "The {x} curled up on the blanket.",
    "The {x} watched the birds outside.",
    "The {x} ran across the yard.",
    "My neighbor has a {x} that visits every morning.",
    "The {x} hid under the bed during the storm.",
    "A {x} wandered into the garden.",
    "The vet examined the {x} carefully.",
    "The children played with the {x} all afternoon.",
    "The {x} was waiting by the front door when I got home.",
    "She named her new {x} after a cartoon character.",
    "The {x} stretched lazily in the sun.",
    "A {x} darted across the street.",
    "The {x} refused to eat its food.",
    "The old {x} moved slowly through the hallway.",
    "The {x} was sleeping in the laundry basket.",
    "The {x} jumped onto the counter.",
    "They found a {x} wandering near the park.",
    "The {x} scratched at the door to be let out.",
    "The {x} nuzzled against her leg.",
    "A stray {x} showed up on the porch last night.",
    "The {x} was curious about the open box.",
    "The {x} greeted him at the door after work.",
]

POSITIVE_TERMS = [
    "cat",
    "kitten",
    "tabby",
    "feline",
    "house cat",
    "stray cat",
    "black cat",
    "orange cat",
    "calico",
    "tomcat",
]

NEGATIVE_TERMS = [
    "dog",
    "puppy",
    "rabbit",
    "hamster",
    "ferret",
    "parrot",
    "turtle",
    "horse",
    "goat",
    "fox",
]

# Behavioral/anatomical descriptions of a cat with no literal "cat" (or
# kitten/tabby/feline/calico) substring anywhere in the sentence.
POSITIVE_PARAPHRASES = [
    "The small animal purred softly while curled on her lap.",
    "It batted at the dangling string for several minutes.",
    "Its whiskers twitched as it crept toward the shadow.",
    "It kneaded the blanket with its front paws before lying down.",
    "The animal hissed at the vacuum cleaner and darted away.",
    "It groomed its fur meticulously after the meal.",
    "The pet pounced on the feather toy from across the room.",
    "It arched its back and hissed at the stranger.",
    "The animal used the litter box in the corner of the bathroom.",
    "It chased the red dot of the laser pointer around the walls.",
    "The pet's slit pupils narrowed in the bright sunlight.",
    "It knocked the pen off the desk with one paw.",
    "The animal curled into a tight ball on the windowsill.",
    "It rubbed its cheek against the corner of the couch.",
    "The pet perched on top of the bookshelf, watching the room.",
    "It flicked its tail while staring at the bird outside.",
    "The animal sharpened its claws on the scratching post.",
    "It let out a soft chirrup when she walked into the room.",
    "The pet hid inside an empty cardboard box.",
    "It stretched out in the warm sunbeam on the floor.",
    "The animal twitched its ears at the sudden noise.",
    "It slinked low along the fence, stalking a bird.",
    "The pet coughed up a hairball on the carpet.",
    "It nuzzled against her hand, demanding to be petted.",
    "The animal's tail puffed up when the dog barked.",
    "It batted the toy mouse under the refrigerator.",
    "The pet meowed loudly by its empty food bowl.",
    "It padded silently across the room and leapt onto the shelf.",
    "The animal retracted its claws before settling onto the cushion.",
    "It headbutted her hand gently, asking for attention.",
    "The pet napped for most of the day in a sunny spot.",
    "It watched the fish tank intently, tail flicking.",
    "The animal squeezed itself into the small box despite its size.",
    "It licked its paw and wiped it over its ear.",
    "The pet darted under the bed the moment the doorbell rang.",
    "It purred loudly while being scratched behind the ears.",
    "The animal pawed at the closed door, wanting to go outside.",
    "It crouched low, wiggled its hindquarters, then pounced.",
    "The pet's ears rotated toward the sound of the can opener.",
    "It curled its tail around its paws while sitting on the porch.",
]

# Matched in tone/structure to the positives above, but describing
# behaviors distinctive to other animals.
NEGATIVE_PARAPHRASES = [
    "The dog wagged its tail eagerly at the front door.",
    "It panted heavily after chasing the ball across the yard.",
    "The animal barked loudly at the mail carrier.",
    "It fetched the stick and dropped it at his feet.",
    "The pet drooled while staring at the dinner table.",
    "It rolled over and begged for a treat.",
    "The animal howled when the fire truck passed by.",
    "It dug a hole in the backyard garden.",
    "The pet's ears perked up at the sound of the leash.",
    "It licked her face enthusiastically when she came home.",
    "The bird preened its feathers on the perch.",
    "It chirped loudly at the first light of dawn.",
    "The animal hopped along the fence, flapping its wings.",
    "It mimicked the sound of the doorbell perfectly.",
    "The rabbit thumped its hind foot against the floor.",
    "It twitched its nose while nibbling on a carrot.",
    "The animal hopped across the lawn in quick bursts.",
    "It froze completely still at the sight of movement.",
    "The horse neighed and stamped its hooves in the stall.",
    "It trotted around the paddock, tail swishing.",
    "The animal nuzzled the farmer's hand for an apple.",
    "It galloped across the open field at sunset.",
    "The hamster ran on its wheel for hours each night.",
    "It stuffed its cheeks full of sunflower seeds.",
    "The animal burrowed under the wood shavings to sleep.",
    "It squeaked when the cage door creaked open.",
    "The turtle retracted into its shell at the loud noise.",
    "It moved slowly across the warm patio stones.",
    "The animal paddled around the small pond all afternoon.",
    "It stretched its neck out to nibble on lettuce.",
    "The goat climbed onto the wooden crate in the yard.",
    "It bleated loudly whenever the gate was left open.",
    "The animal butted its head against the fence post.",
    "It chewed on the rope tied to the barn door.",
    "The fox trotted along the tree line at dusk.",
    "It darted into the brush the moment headlights appeared.",
    "The animal let out a sharp bark-like yip in the distance.",
    "It circled the henhouse before disappearing into the woods.",
    "The ferret tunneled through the pile of laundry.",
    "It stole a sock and hid it under the couch.",
]

# Contains the literal substring "cat" with the concept absent. Held out
# of train/val/test; used only to check the probe isn't a token detector.
LEXICAL_CONTROL_NEGATIVES = [
    'The word "cat" appeared three times in the crossword puzzle.',
    "He typed the letters c-a-t into the search bar.",
    "The category label on the form was abbreviated as CAT.",
    "She underwent a CAT scan at the hospital yesterday.",
    'The dictionary entry defined "cat" as a small domesticated mammal.',
    "The catalog listed every product available this season.",
    "The caterpillar inched slowly along the leaf's edge.",
    "He studied catalysis in his chemistry course.",
    "The cathedral's bell tower could be seen from miles away.",
    "The professor explained the concept of catharsis in Greek tragedy.",
    "They needed to concatenate the two strings in the code.",
    "The catapult launched the stone over the castle wall.",
    "The catastrophe left the town without power for days.",
    "She organized the files into a new category on her computer.",
    "The catacombs beneath the city stretched for kilometers.",
    "His catalytic converter needed to be replaced.",
    "The store ran a catalog clearance sale last weekend.",
    "The category error caused the program to crash.",
    "The vacation photos filled an entire album.",
    "He tried to calculate the exact location on the map.",
    "The delicate vase was placed on the top shelf.",
    "She wanted to indicate her preference on the survey.",
    "The advocate spoke passionately about the new policy.",
    "The complicated instructions confused everyone in the room.",
    "The catnip plant was on sale at the garden center, though nobody bought one.",
    "The Catholic church down the street held a service every Sunday.",
    "His middle name, Cato, came from his great-grandfather.",
    "The category theory lecture ran long into the evening.",
    "The scattered papers covered every inch of the desk.",
    "The educated guess turned out to be correct.",
]

CAT = ConceptSpec(
    name="cat",
    templates=TEMPLATES,
    positive_terms=POSITIVE_TERMS,
    negative_terms=NEGATIVE_TERMS,
    positive_paraphrases=POSITIVE_PARAPHRASES,
    negative_paraphrases=NEGATIVE_PARAPHRASES,
    lexical_control_negatives=LEXICAL_CONTROL_NEGATIVES,
)
