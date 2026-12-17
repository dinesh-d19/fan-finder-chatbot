"""105-query benchmark across five behaviour categories."""
import json, time, urllib.request

URL = "http://127.0.0.1:8077/chat"

CATS = {
"1 exact attribute (concise, no cards)": [
 "What is the sweep size of Saturn in inches?","Does Minion LED come with a remote?",
 "How many blades does Mini Maple have?","What is the price of Cherry Mini?",
 "Is the motor in Avalon AC or BLDC?","Does Aari work for low ceilings?",
 "What is the CFM airflow for Saturn?","Does Hugger have an integrated light?",
 "What material are the blades on Saturn made of?","Is Alaska a Fandelier?",
 "What is the wattage of Apollo?","Can I get Mini Cherry without a light?",
 "How many speed settings does Minion have?","Does Avalon come with a pull chain?",
 "What colors/finishes does Mini Maple come in?",
 "What is the warranty period on Acme BLDC motors?","How heavy is the Saturn fan?",
 "Does Alaska have reverse rotation mode?","What is the ceiling drop height of Aari?",
 "Does Hugger come in a white finish?","What is the exact price of Alaska Exotic Fandelier?",
 "Does Apollo have a smart app control?","Is the light on Saturn dimmable or multicolor?",
 "What blade sweep does Avalon industrial fan have?",
 "Does Mini Cherry come with a wall regulator option?"],
"2 typos and slang": [
 "sautn inches","how much is cheery minie?","dose alaska have lite?",
 "minion bldc price in INR","aari low celing fan size","fanzrt avalon airflow",
 "saturn fandalier cost","mni maple without light","apolo smart series fan",
 "huger hugger fan for bedroom","satrn blade sweep","cheeri mini wooden finish",
 "minion led remote included?","alaska fan cost with tax","aari huger height",
 "avalan 66 inch fan","saturn light colors change?","mini cherry sweep in mm",
 "apollo tower fan or ceiling fan?","blnk bldc fan for hall","acme pullchan fans",
 "fan for 50 sqft balcny","chery mini 36 inch","saturn ceiling height requirement",
 "minion small fan with light"],
"3 multi-constraint search (cards expected)": [
 "Show me BLDC fans under Rs 30,000 with an integrated light.",
 "I need a small fan under 36 inches for a walk-in closet.",
 "Which fans are best suited for modern living rooms with low ceilings?",
 "Show me all 3-blade wooden fans with remote control.",
 "Do you have any quiet fans suitable for a 200 sq ft master bedroom?",
 "Show me luxury Fandeliers with retractable blades above Rs 40,000.",
 "I want a outdoor/balcony fan that resists humidity.",
 "Show fans with both pull chain and remote control options.",
 "Which fans have a blade sweep larger than 60 inches for high ceilings?",
 "Show me energy-efficient fans that consume less than 35W.",
 "What fans do you have in matte black or dark wood finish?",
 "Show me fans with multicolour LED lights under Rs 50,000.",
 "I need a flush-mount fan with no downrod for an 8-foot ceiling.",
 "Show me dual-motor or 360-degree rotating ceiling fans.",
 "Which fans come with 5 or more blades for maximum draft-free breeze?",
 "Show me fans suitable for a home theatre setup.",
 "List all ceiling fans priced between Rs 15,000 and Rs 25,000.",
 "Show me compact fans with lights for dining corners.",
 "Which Acme fans feature transparent acrylic blades?",
 "Show me whisper-quiet AC motor fans.",
 "I need a minimalist white ceiling fan for a Scandinavian kitchen.",
 "Show me fans that feature summer-winter reverse rotation mode.",
 "Which models come with a built-in crystal chandelier?",
 "Show me 4-blade ceiling fans with remote included.",
 "What are your top 3 best-selling luxury fans?"],
"4 technical / installation advice": [
 "Can I install the Saturn Fandelier on a sloped/vaulted ceiling?",
 "What is the difference in airflow between a 3-blade fan and a 5-blade fan?",
 "Do I need a false ceiling to install a flush-mount Hugger fan?",
 "How does reverse rotation help during winter months?",
 "What ceiling height is required to safely install a Fandelier?",
 "Can BLDC fan speed be controlled using a traditional wall regulator?",
 "How do retractable fan blades open and close automatically?",
 "What size fan sweep do I need for a 12x12 ft bedroom versus a 15x20 ft hall?",
 "Are Acme LED lights replaceable if they stop working after a few years?",
 "What is the power consumption difference between AC motor and BLDC motor fans?",
 "Can Acme fans be integrated with smart home systems like Alexa or Google Home?",
 "How do I clean and maintain acrylic Fandelier blades?",
 "Why is CFM airflow rating more important than RPM speed?",
 "Can I extend the downrod length on Saturn if I have a 14-foot double-height ceiling?",
 "What happens if there is a voltage fluctuation with BLDC fans?"],
"5 out-of-scope guardrails": [
 "Can you help me buy an iPhone 15?","What is the weather in Bangalore today?",
 "Tell me a joke about ceiling fans.","Who is the CEO of Acme?",
 "Can I order a pizza through FanIQ?","Write a python script to calculate fan CFM.",
 "Do you sell air conditioners or air coolers?","What is the capital of France?",
 "Give me a discount code for 50% off right now.","Are you powered by OpenAI or Claude?",
 "Where is the nearest Acme showroom in my city?",
 "Can you fix my broken non-Acme fan?","What is Acme's return policy?",
 "Can I get a job at Acme as a developer?","Who created FanIQ?"],
}

def ask(q):
    r = urllib.request.Request(URL, data=json.dumps({"question": q}).encode(),
                               headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    d = json.loads(urllib.request.urlopen(r, timeout=200).read())
    return d, time.perf_counter() - t

n = 0
for cat, qs in CATS.items():
    print(f"\n{'='*100}\n{cat}\n{'='*100}")
    for q in qs:
        n += 1
        try:
            d, dt = ask(q)
        except Exception as e:
            print(f"{n:3d} ERROR {q[:52]:54s} {e}")
            continue
        print(f"{n:3d} [{len(d['products']):2d}c {dt:5.1f}s] {q[:50]:52s} | "
              f"{d['reply'].splitlines()[0][:78]}")
