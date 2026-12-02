import nltk
import re, json
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet, stopwords
from wordcloud import WordCloud
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from random_username.generate import generate_username
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('vader_lexicon')
nltk.download('omw-1.4')
wordLemmatizer = WordNetLemmatizer()
stopWords = set(stopwords.words('english'))
sentimentAnalyzer = SentimentIntensityAnalyzer()

# Welcome User
def welcomeUser():
    print("\nWelcome to the text analysis tool, I will mine and analyze a body of text from a file you give me!")

# Get Username
def getUsername():
    
    maxAttempts = 3
    attempts = 0

    while attempts < maxAttempts:

        # Print message prompting user to input their name
        inputPrompt = ""
        if attempts == 0:
            inputPrompt = "\nTo begin, please enter your username:\n"
        else:
            inputPrompt = "\nPlease try again:\n"
        usernameFromInput = input(inputPrompt)

        # Validate username
        if len(usernameFromInput) < 5 or not usernameFromInput.isidentifier():
            print("Your username must be at least 5 characters long, alphanumeric only (a-z/A-Z/0-9, have no spaces and cannot start with a number) ")
        else:
            return usernameFromInput

        attempts += 1

    print("\nExhausted all " + str(maxAttempts) + " attempts, Assigning username instead...")
    return generate_username()[0]

# Greet the user
def greetUser(name):
    print("Hello, " + name)

# Get text from file    
def getArticleText():
    f = open("files/article.txt", "r")
    rawText = f.read()
    f.close()
    return rawText.replace("\n", "").replace("\r", "")

# Extract Sentences from raw text body
def tokenizeSentences(rawText):
    return sent_tokenize(rawText)

# Extract Words from list of sentences
def tokenizeWords(sentences):
    words = []
    for sentence in sentences:
        words.extend(word_tokenize(sentence))
    return words

# Get the key sentences based on search pattern of key words
def extractKeySentences(sentences, searchPattern):
    matchedSentences = []
    for sentence in sentences:
       # If sentence matches desired pattern, add to matchedSentences
       if re.search(searchPattern, sentence.lower()):
            matchedSentences.append(sentence)
    return matchedSentences

# Get the average number of words per sentence excluding punctuation
def getWordsPerSentence(sentences):
    totalWords = 0
    for sentence in sentences:
        totalWords += (len(sentence.split(" ")))
    return totalWords / len(sentences)

# Convert part of speech from pos_tag() function
# into wordnet compatible pos tag
posToWordNetTag = {
    'J': wordnet.ADJ,
    'V': wordnet.VERB,
    'N': wordnet.NOUN,
    'R': wordnet.ADV
}

def treebankPosToWordnetPos(partOfSpeech):
    posFirstChar = partOfSpeech[0]
    if posFirstChar in posToWordNetTag:
        return posToWordNetTag[posFirstChar]
    return wordnet.NOUN

# Convert raw list of (words, POS) tuple to a list of strings
# that only include valid english words
def cleansedWordList(posTaggedWordTuples):
    cleansedWords = []
    invalidWordPattern = "[^a-zA-Z-]"
    for posTaggedWordTuple in posTaggedWordTuples:
        word = posTaggedWordTuple[0]
        pos = posTaggedWordTuple[1]
        cleansedWord = word.replace("-", "").lower()
        if (not re.search(invalidWordPattern, cleansedWord)) and len(word) > 1 and cleansedWord not in stopWords:
            cleansedWords.append(wordLemmatizer.lemmatize(cleansedWord, treebankPosToWordnetPos(pos)))
    return cleansedWords

# Get user details
welcomeUser()
username = getUsername()
greetUser(username)

# Extract and tokenize text
articleTextRaw = getArticleText()
articleSentences = tokenizeSentences(articleTextRaw)
articleWords = tokenizeWords(articleSentences)

# Get sentence analytics
stockSearchPattern = "[0-9]|[%$£€]|thousand|million|billion|trillion|profit|loss"
keySentences = extractKeySentences(articleSentences, stockSearchPattern)
wordsPerSentence = getWordsPerSentence(articleSentences)

#Get Word Analytics
wordsPosTagged = nltk.pos_tag(articleWords)
articleWordsCleansed = cleansedWordList(wordsPosTagged)

# Generate Word Cloud
separator = " "
wordCloudFilePath = "results/wordcloud.png"
wordCloud = WordCloud(width = 1000, height = 700, \
    background_color="white", colormap="Set3", collocations=False).generate(separator.join(articleWordsCleansed))
wordCloud.to_file(wordCloudFilePath)

# Run Sentiment Analysis
sentimentResult = sentimentAnalyzer.polarity_scores(articleTextRaw)

# Collate Analysis Into one dictionary
finalResult = {
    "username": username,
    "data":{
        "keySentences": keySentences,
        "wordsPerSentence": round(wordsPerSentence, 1),
        "sentiment": sentimentResult,
        "wordCloudFilePath": wordCloudFilePath
    },
    "metadata":{
        "sentencesAnalyzed": len(articleSentences),
        "wordsAnalyzed": len(articleWordsCleansed)
    }
}
finalResultJson = json.dumps(finalResult, indent=4)

# Print for testing
print(finalResultJson)
