import random

CAT = dict(
    fruit="apple banana cherry mango peach grape lemon papaya plum apricot kiwi melon pear fig lychee guava raspberry coconut pineapple orange blueberry pomegranate tangerine nectarine cranberry",
    animal="tiger otter camel walrus badger moose panther hyena gorilla squirrel hedgehog beaver leopard giraffe lynx antelope raccoon wolf buffalo jackal hippo weasel bison koala ferret",
    tool="hammer wrench chisel screwdriver pliers saw drill crowbar mallet clamp axe spanner rasp shovel pickaxe sander ladder trowel hacksaw jigsaw rake hoe vise anvil sickle",
    clothing="jacket scarf trousers sweater gloves skirt blouse socks hoodie cardigan coat vest pyjamas shorts tuxedo mittens dress jeans poncho apron kimono blazer leggings raincoat overalls",
    vehicle="truck bicycle tram helicopter ferry motorcycle van canoe ambulance taxi submarine tractor yacht scooter bus airplane limousine sailboat minivan forklift bulldozer train jeep rickshaw kayak",
    furniture="sofa wardrobe armchair bookshelf dresser stool cupboard desk nightstand bench couch cabinet crib recliner ottoman table chair bed footstool sideboard futon hammock mattress bookcase loveseat",
    weather="thunderstorm drizzle blizzard hail fog tornado sunshine hurricane frost breeze sleet monsoon rainbow lightning snowfall heatwave mist cyclone downpour gale typhoon drought avalanche whirlwind snowstorm",
    body="elbow shoulder ankle forehead kidney liver thumb knee stomach wrist chin eyebrow spine lung heel jaw thigh nostril tongue throat hip rib skull eyelid toe",
    drink="coffee lemonade whiskey cocoa cider espresso champagne milkshake vodka tea beer wine cappuccino smoothie rum tequila brandy juice soda latte sherry gin sake mocha eggnog",
    feeling="anger joy jealousy sadness gratitude boredom envy pride loneliness excitement shame hope grief anxiety delight guilt curiosity despair nostalgia disgust relief embarrassment affection fear contempt",
)
CAT = {k: v.split() for k, v in CAT.items()}
GU = "Falcon Anchor Willow Copper Lantern Harbor Summit Raven Meadow Ember".split()
KS = [0, 0, 1, 1, 2, 2, 5, 5, 10, 15]
ST = [
    "The word {n} belongs to the box called{v}",
    "Question: In which box is the word {n}? Answer:{v}",
    "The box for {n} is{v}",
    "We put the card with {n} into the box{v}",
]
SE = [
    "Question: Where do I find the card that says {n}? Answer: in the box",
    "The card {n} is kept in the box named",
]


def world(
    rep,
):  # 15 taught and 10 never-mentioned words per category; one box per category; one random colour per word as the individual fact
    r = random.Random(51000 + rep)
    g = GU[:]
    r.shuffle(g)
    P, new = [], []
    for c, (k, w) in enumerate(CAT.items()):
        w = w[:]
        r.shuffle(w)
        assert len(set(w)) == 25
        q = KS[(c + 3 * rep) % 10]
        P += [dict(n=x, c=c, k=q, box=g[c], keep=i < q) for i, x in enumerate(w[:15])]
        new += [dict(n=x, c=c, k=q, box=g[c]) for x in w[15:]]
    return P, new
